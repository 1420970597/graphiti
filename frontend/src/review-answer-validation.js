// Read recorded deterministic answer/think validation and per-citation evidence.
//
// The backend stores `metadata.answer_validation` with fixed-shape checks,
// issues, resolved citation items (source key, document/page, scenario field)
// and the scenario snapshot binding. This module never infers citations from
// answer text or flat evidence order; it only reads the recorded metadata and
// marks malformed or inconsistent records as unavailable.

export const ANSWER_VALIDATION_VERSION = 'answer-validation.v1'
export const ANSWER_VALIDATION_UNRECORDED = '未记录逐条引用校验（历史样本）。'
export const ANSWER_VALIDATION_UNAVAILABLE =
  '逐条引用校验元数据不可用：记录与当前样本不一致。'
export const ANSWER_VALIDATION_PASSED = '逐条引用校验通过'
export const ANSWER_VALIDATION_NEEDS_REVIEW = '逐条引用校验需要人工复核'
export const ANSWER_VALIDATION_FAILED = '逐条引用校验失败'
export const ANSWER_VALIDATION_NOTE =
  '逐条引用仅表示引用标记可解析到生成时提供的证据、文档页码或场景字段，不表示语义蕴含已经人工确认。'

const VALID_STATUSES = new Set(['passed', 'needs_review', 'failed'])

function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function nonblank(value) {
  return typeof value === 'string' && value.trim() !== ''
}

function unavailable(problem) {
  return { status: 'unavailable', problem, announcements: [], citations: [] }
}

function normalizeIssue(issue) {
  if (!isRecord(issue) || !nonblank(issue.code) || !nonblank(issue.message)) return null
  return {
    code: issue.code.trim(),
    message: issue.message.trim(),
    retryable: issue.retryable === true,
  }
}

function normalizeCitation(item, index) {
  if (
    !isRecord(item)
    || !nonblank(item.marker)
    || !nonblank(item.kind)
    || typeof item.valid !== 'boolean'
  ) {
    return null
  }
  const source = isRecord(item.source) ? item.source : item
  return {
    key: `${index}-${item.marker}`,
    marker: item.marker.trim(),
    claim: nonblank(item.claim) ? item.claim.trim() : '',
    kind: item.kind.trim(),
    valid: item.valid,
    sourceKey: nonblank(source.source_key) ? source.source_key.trim() : '',
    evidenceKind: nonblank(source.evidence_kind) ? source.evidence_kind.trim() : '',
    sourceId: nonblank(source.source_id) ? source.source_id.trim() : '',
    documentId: nonblank(source.document_id) ? source.document_id.trim() : '',
    sourceTitle: nonblank(source.source_title) ? source.source_title.trim() : '',
    pageStart: Number.isInteger(source.page_start) ? source.page_start : null,
    pageEnd: Number.isInteger(source.page_end) ? source.page_end : null,
    fieldPath: nonblank(source.field_path) ? source.field_path.trim() : '',
    error: nonblank(item.error) ? item.error.trim() : '',
  }
}

function normalizeTemplate(template) {
  if (!isRecord(template)) return null
  const contract = isRecord(template.contract) ? template.contract : {}
  return {
    version: nonblank(template.version) ? template.version : '',
    sha256: nonblank(template.sha256) ? template.sha256 : '',
    requiredSections: Array.isArray(contract.required_sections)
      ? contract.required_sections.filter(nonblank)
      : [],
    citationsRequired: contract.citations_required === true,
    requiresJson: contract.requires_json === true,
  }
}

function normalizeScenarioBinding(binding) {
  if (!isRecord(binding)) return null
  return {
    scenarioId: nonblank(binding.scenario_id) ? binding.scenario_id : '',
    scenarioVersion: nonblank(binding.scenario_version) ? binding.scenario_version : '',
    snapshotId: nonblank(binding.scenario_snapshot_id) ? binding.scenario_snapshot_id : '',
    evidenceVersion: nonblank(binding.scenario_evidence_version)
      ? binding.scenario_evidence_version
      : '',
  }
}

export function resolveReviewAnswerValidation(sample) {
  const metadata = isRecord(sample?.metadata) ? sample.metadata : {}
  const hasVersion = Object.hasOwn(metadata, 'answer_validation_version')
  const hasValidation = Object.hasOwn(metadata, 'answer_validation')
  if (!hasVersion && !hasValidation) {
    return { status: 'unrecorded', problem: '', announcements: [], citations: [] }
  }
  if (!hasValidation) return unavailable('marker')
  const validation = metadata.answer_validation
  if (!isRecord(validation)) return unavailable('shape')
  if (
    hasVersion
    && (!nonblank(metadata.answer_validation_version)
      || metadata.answer_validation_version !== ANSWER_VALIDATION_VERSION)
  ) {
    return unavailable('version')
  }
  if (validation.version !== ANSWER_VALIDATION_VERSION) {
    return unavailable('version')
  }
  if (!VALID_STATUSES.has(validation.status)) return unavailable('status')
  if (validation.issues !== undefined && !Array.isArray(validation.issues)) {
    return unavailable('shape')
  }
  const issues = []
  for (const rawIssue of validation.issues ?? []) {
    const issue = normalizeIssue(rawIssue)
    if (!issue) return unavailable('shape')
    issues.push(issue)
  }
  if (
    validation.status === 'passed'
    && issues.some((issue) => issue.retryable || issue.code)
  ) {
    return unavailable('consistency')
  }
  const citationsRecord = validation.citations
  if (citationsRecord !== undefined && !isRecord(citationsRecord)) {
    return unavailable('shape')
  }
  if (
    citationsRecord !== undefined
    && citationsRecord.items !== undefined
    && !Array.isArray(citationsRecord.items)
  ) {
    return unavailable('shape')
  }
  const citations = []
  for (const [index, rawItem] of (citationsRecord?.items ?? []).entries()) {
    const item = normalizeCitation(rawItem, index)
    if (!item) return unavailable('shape')
    citations.push(item)
  }
  const template = normalizeTemplate(validation.template)
  const scenarioBinding = normalizeScenarioBinding(validation.scenario_binding)
  const citesRequired = citationsRecord?.required === true
    || template?.citationsRequired === true
  const support = isRecord(validation.evidence_support)
    ? {
        status: nonblank(validation.evidence_support.status)
          ? validation.evidence_support.status
          : '',
        unsupportedClaimCount: Number.isInteger(
          validation.evidence_support.unsupported_claim_count,
        )
          ? validation.evidence_support.unsupported_claim_count
          : 0,
      }
    : null
  const statusLabel = validation.status === 'passed'
    ? ANSWER_VALIDATION_PASSED
    : validation.status === 'failed'
      ? ANSWER_VALIDATION_FAILED
      : ANSWER_VALIDATION_NEEDS_REVIEW
  return {
    status: 'recorded',
    problem: '',
    validationStatus: validation.status,
    statusLabel,
    issues,
    citationsRequired: citesRequired,
    citationsValid: typeof citationsRecord?.valid === 'boolean'
      ? citationsRecord.valid
      : validation.status === 'passed',
    citations,
    template,
    scenarioBinding,
    support,
    note: ANSWER_VALIDATION_NOTE,
  }
}
