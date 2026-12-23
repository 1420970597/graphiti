// Read the recorded per-stage input evidence of an authorized review sample.
//
// `stage_sources` is the only association the server records between a
// generation stage and the graph evidence it consumed. Its `source_keys` are
// exact `${kind}:${source_id}` strings, so this module never splits a key on
// ':' and never falls back to the flat evidence order. A recorded key order
// says what the generator logged, not that a claim was semantically verified.

export const STAGE_SOURCES_VERSION = 'stage-sources.v1'
export const STAGE_EVIDENCE_LABELS = {
  question: '问题',
  think: 'think',
  answer: '答案',
}
export const STAGE_EVIDENCE_UNRECORDED = '未记录阶段输入证据（历史样本）。'
export const STAGE_EVIDENCE_UNAVAILABLE =
  '阶段输入证据不可用：记录与当前样本不一致。下方原始来源证据仍可查看。'
export const STAGE_EVIDENCE_NOTE =
  '阶段来源仅表示生成时记录的证据键与顺序，不表示语义引用已经核验。'

const STAGE_RECORD_FIELDS = {
  question: ['prompt_version', 'source_keys', 'source_sha256', 'goal', 'budget'],
  think: ['prompt_version', 'source_keys', 'source_sha256'],
  answer: ['prompt_version', 'source_keys', 'source_sha256'],
}

function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function isNonblankText(value) {
  return typeof value === 'string' && value.trim() !== ''
}

function hasExactFields(record, expectedFields) {
  const fields = Object.keys(record)
  return fields.length === expectedFields.length
    && expectedFields.every((field) => Object.hasOwn(record, field))
}

function unavailable(problem) {
  return { status: 'unavailable', problem, note: '', stages: [] }
}

export function evidenceSourceKey(reference) {
  if (
    !isRecord(reference)
    || !isNonblankText(reference.kind)
    || !isNonblankText(reference.source_id)
  ) {
    return ''
  }
  return `${reference.kind}:${reference.source_id}`
}

function stageTemplateVersion(metadata, stage) {
  const value = stage === 'think'
    ? metadata.think_template_version
    : stage === 'answer'
      ? metadata.answer_template_version
      : null
  return isNonblankText(value) ? value : ''
}

function stageGenerationRecord(sample, stage) {
  const stages = sample?.provenance?.generation_stages
  return isRecord(stages) && isRecord(stages[stage]) ? stages[stage] : {}
}

function describeStage({ stage, record, sample, sources }) {
  const generation = stageGenerationRecord(sample, stage)
  const modelId = isNonblankText(generation.model_id) ? generation.model_id : ''
  const promptVersion = record.prompt_version
  const templateVersion = stageTemplateVersion(sample?.metadata ?? {}, stage)
  const versionParts = []
  if (modelId) versionParts.push(`模型 ${modelId}`)
  if (promptVersion) versionParts.push(`提示 ${promptVersion}`)
  if (templateVersion) versionParts.push(`模板 ${templateVersion}`)
  const goal = stage === 'question' && isNonblankText(record.goal) ? record.goal : ''
  const budget = stage === 'question' && Number.isInteger(record.budget) ? record.budget : null
  const goalParts = []
  if (goal) goalParts.push(`覆盖目标 ${goal}`)
  if (budget !== null) goalParts.push(`问题预算 ${budget}`)
  return {
    stage,
    title: `${STAGE_EVIDENCE_LABELS[stage]}阶段`,
    modelId,
    promptVersion,
    templateVersion,
    versionLine: versionParts.join(' · '),
    goal,
    budget,
    goalLine: goalParts.join(' · '),
    sources,
  }
}

export function resolveReviewStageEvidence(sample) {
  const metadata = isRecord(sample?.metadata) ? sample.metadata : {}
  const hasVersion = 'stage_sources_version' in metadata
  const hasSources = 'stage_sources' in metadata
  // A legacy sample without either marker is readable history, not corruption.
  if (!hasVersion && !hasSources) {
    return { status: 'unrecorded', problem: '', note: '', stages: [] }
  }
  if (hasVersion !== hasSources) return unavailable('marker')
  if (metadata.stage_sources_version !== STAGE_SOURCES_VERSION) return unavailable('version')
  if (!isRecord(metadata.stage_sources)) return unavailable('shape')
  const includeThink = metadata.include_think
  if (typeof includeThink !== 'boolean') return unavailable('shape')

  const expectedStages = includeThink
    ? ['question', 'think', 'answer']
    : ['question', 'answer']
  const stageSources = metadata.stage_sources
  if (
    Object.keys(stageSources).length !== expectedStages.length
    || expectedStages.some((stage) => !Object.hasOwn(stageSources, stage))
  ) {
    return unavailable('shape')
  }

  const graphEvidence = (Array.isArray(sample?.evidence) ? sample.evidence : [])
    .filter((reference) => isRecord(reference) && reference.kind !== 'scenario_field')
  const recordsByKey = new Map()
  for (const reference of graphEvidence) {
    const key = evidenceSourceKey(reference)
    if (!key) return unavailable('membership')
    if (recordsByKey.has(key)) return unavailable('duplicate')
    recordsByKey.set(key, reference)
  }

  const stages = []
  const stageKeys = {}
  for (const stage of expectedStages) {
    const record = stageSources[stage]
    if (!isRecord(record) || !hasExactFields(record, STAGE_RECORD_FIELDS[stage])) {
      return unavailable('shape')
    }
    if (
      !isNonblankText(record.prompt_version)
      || typeof record.source_sha256 !== 'string'
      || record.source_sha256.length !== 64
      || /[^0-9a-f]/.test(record.source_sha256)
    ) {
      return unavailable('shape')
    }
    const generationPromptVersion = stageGenerationRecord(sample, stage).prompt_version
    if (generationPromptVersion !== undefined && generationPromptVersion !== record.prompt_version) {
      return unavailable('version')
    }
    const sourceKeys = record.source_keys
    if (
      !Array.isArray(sourceKeys)
      || sourceKeys.length === 0
      || sourceKeys.some((key) => !isNonblankText(key))
    ) {
      return unavailable('shape')
    }
    if (new Set(sourceKeys).size !== sourceKeys.length) return unavailable('duplicate')
    if (sourceKeys.some((key) => !recordsByKey.has(key))) return unavailable('membership')
    if (stage === 'question') {
      if (!isNonblankText(record.goal)) return unavailable('shape')
      if (!Number.isInteger(record.budget) || record.budget < 1 || record.budget > 50) {
        return unavailable('shape')
      }
    }
    stageKeys[stage] = sourceKeys
    stages.push(describeStage({
      stage,
      record,
      sample,
      sources: sourceKeys.map((key) => ({ key, ref: recordsByKey.get(key) })),
    }))
  }

  const { question, think, answer } = stageKeys
  if (includeThink && (
    think.length !== answer.length
    || think.some((key, index) => key !== answer[index])
    || stageSources.think.source_sha256 !== stageSources.answer.source_sha256
  )) {
    return unavailable('think-answer')
  }
  if (new Set([...question, ...answer]).size !== recordsByKey.size) {
    return unavailable('membership')
  }

  return { status: 'recorded', problem: '', note: STAGE_EVIDENCE_NOTE, stages }
}
