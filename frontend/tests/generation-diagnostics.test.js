import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  formatGenerationDiagnosticCopyText,
  formatGenerationDiagnosticText,
  normalizeGenerationDiagnostic,
  parseGenerationErrorText,
  resolveGenerationDiagnostic,
} from '../src/generation-diagnostics.js'

const RAW_PROVIDER_MARKER = 'RAW_PROVIDER_RESPONSE_MARKER'
const USER_TEXT_MARKER = 'SYNTHETIC_USER_DOCUMENT_TEXT'
const SECRET_MARKER = 'sk-synthetic-secret-marker'
const URL_MARKER = 'https://secret.example.invalid/private'
const TASK_ID = '00000000-0000-4000-8000-000000000001'

let vite
let GenerationFailureDiagnostics

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ GenerationFailureDiagnostics } = await vite.ssrLoadModule(
    '/src/GenerationFailureDiagnostics.jsx',
  ))
})

after(async () => {
  await vite?.close()
})

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim()
}

test('parses the canonical generation diagnostic and ignores raw server text', () => {
  const diagnostic = parseGenerationErrorText(
    'Graphiti generation failed [GEN_MODEL_RESPONSE_INVALID] '
    + `(stage=answer_generation; retryable=no; task=${TASK_ID}): `
    + `${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}. Guidance: ${SECRET_MARKER} ${URL_MARKER}`,
  )

  assert.ok(diagnostic)
  assert.equal(diagnostic.code, 'GEN_MODEL_RESPONSE_INVALID')
  assert.equal(diagnostic.stage, 'answer_generation')
  assert.equal(diagnostic.stageLabel, '生成答案')
  assert.equal(diagnostic.retryable, false)
  assert.equal(diagnostic.retryLabel, '确定性失败，不会自动重试')
  assert.equal(diagnostic.taskId, TASK_ID)
  assert.match(diagnostic.summary, /模型返回结构/)
  assert.match(diagnostic.guidance, /JSON/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(JSON.stringify(diagnostic).includes(forbidden), false)
  }
})

test('normalizes structured diagnostics and rejects unsafe identifiers', () => {
  const diagnostic = normalizeGenerationDiagnostic({
    code: 'GEN_MODEL_UNAVAILABLE',
    stage: 'question_generation',
    retryable: true,
    summary: `${RAW_PROVIDER_MARKER} ${URL_MARKER}`,
    guidance: `${SECRET_MARKER} ${USER_TEXT_MARKER}`,
    task_id: `not-a-task ${USER_TEXT_MARKER}`,
    job_id: 'safe-job:1',
  })

  assert.ok(diagnostic)
  assert.equal(diagnostic.code, 'GEN_MODEL_UNAVAILABLE')
  assert.equal(diagnostic.stageLabel, '生成问题')
  assert.equal(diagnostic.retryLabel, '可重试的临时失败')
  assert.equal(diagnostic.taskId, '')
  assert.equal(diagnostic.jobId, 'safe-job:1')
  assert.equal(JSON.stringify(diagnostic).includes(RAW_PROVIDER_MARKER), false)
  assert.equal(JSON.stringify(diagnostic).includes(SECRET_MARKER), false)
  assert.equal(JSON.stringify(diagnostic).includes(URL_MARKER), false)
})

test('unknown code uses generic guidance without echoing server text', () => {
  const diagnostic = normalizeGenerationDiagnostic({
    code: 'GEN_FUTURE_UNKNOWN',
    stage: 'validation',
    retryable: false,
    summary: `${RAW_PROVIDER_MARKER} ${URL_MARKER}`,
    guidance: `${SECRET_MARKER} ${USER_TEXT_MARKER}`,
  })

  assert.ok(diagnostic)
  assert.equal(diagnostic.code, 'GEN_FUTURE_UNKNOWN')
  assert.match(diagnostic.summary, /未分类的错误码/)
  assert.match(diagnostic.guidance, /联系管理员/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(JSON.stringify(diagnostic).includes(forbidden), false)
  }
})

test('resolves diagnostics from task, legacy job errors, and failed results', () => {
  const fromTask = resolveGenerationDiagnostic({
    task: {
      task_id: TASK_ID,
      status: 'failed',
      error: 'Graphiti generation failed [GEN_ANSWER_GENERATION_FAILED] '
        + '(stage=answer_generation; retryable=no): hidden Guidance: hidden',
    },
  })
  const fromLegacy = resolveGenerationDiagnostic({
    job: {
      task_id: TASK_ID,
      job_id: 'job-1',
      error: 'Task failed while calling the configured graph or model service',
    },
  })
  const fromResult = resolveGenerationDiagnostic({
    result: {
      task_id: TASK_ID,
      status: 'failed',
      stop_reason: 'no_supported_samples',
    },
  })
  const unclassified = resolveGenerationDiagnostic({
    task: {
      task_id: TASK_ID,
      status: 'failed',
      error: `${RAW_PROVIDER_MARKER} at ${URL_MARKER}`,
    },
  })

  assert.equal(fromTask.code, 'GEN_ANSWER_GENERATION_FAILED')
  assert.equal(fromTask.stageLabel, '生成答案')
  assert.equal(fromLegacy.code, 'GEN_INTERNAL_FAILED')
  assert.equal(fromLegacy.jobId, 'job-1')
  assert.equal(fromResult.code, 'GEN_NO_SUPPORTED_SAMPLES')
  assert.equal(fromResult.stageLabel, '生成答案')
  assert.equal(unclassified.code, 'GEN_UNCLASSIFIED')
  assert.equal(unclassified.knownCode, false)
  assert.equal(JSON.stringify(unclassified).includes(RAW_PROVIDER_MARKER), false)
  assert.equal(JSON.stringify(unclassified).includes(URL_MARKER), false)
  assert.equal(resolveGenerationDiagnostic({ task: { task_id: TASK_ID } }), null)
})

test('copy text contains only sanitized stage, identifiers, code, and guidance', () => {
  const diagnostic = parseGenerationErrorText(
    'Graphiti generation failed [GEN_THINK_GENERATION_FAILED] '
    + `(stage=think_generation; retryable=no; task=${TASK_ID}): `
    + `${RAW_PROVIDER_MARKER}. Guidance: ${URL_MARKER}`,
  )
  const text = formatGenerationDiagnosticCopyText(diagnostic, {
    jobId: 'job-1',
    rawProviderResponse: RAW_PROVIDER_MARKER,
    userText: USER_TEXT_MARKER,
  })

  assert.match(text, /错误码: GEN_THINK_GENERATION_FAILED/)
  assert.match(text, /失败阶段: 生成分析内容 \(think_generation\)/)
  assert.match(text, /重试分类: 确定性失败，不会自动重试/)
  assert.match(text, new RegExp(`任务: ${TASK_ID}`))
  assert.match(text, /作业: job-1/)
  assert.match(text, /处理建议:/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(text.includes(forbidden), false)
  }
})

test('diagnostics component renders stage, code, retry state, task, and copy action', () => {
  const markup = renderToStaticMarkup(React.createElement(GenerationFailureDiagnostics, {
    diagnostic: {
      code: 'GEN_MODEL_RATE_LIMITED',
      stage: 'answer_generation',
      retryable: true,
      task_id: TASK_ID,
    },
    jobId: 'job-1',
  }))
  const text = visibleText(markup)

  assert.match(text, /可重试的临时失败/)
  assert.match(text, /GEN_MODEL_RATE_LIMITED/)
  assert.match(text, /模型服务触发限流/)
  assert.match(text, /失败阶段/)
  assert.match(text, /生成答案/)
  assert.match(text, new RegExp(TASK_ID))
  assert.match(text, /job-1/)
  assert.match(text, /复制诊断/)
  assert.match(text, /处理建议/)
  assert.doesNotMatch(text, /RAW_PROVIDER_RESPONSE_MARKER/)

  const summary = formatGenerationDiagnosticText(
    normalizeGenerationDiagnostic({ code: 'GEN_JOB_TIMEOUT', stage: 'answer_generation' }),
  )
  assert.match(summary, /生成任务超过时间限制/)
})
