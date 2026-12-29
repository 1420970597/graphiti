import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  formatUserFacingError,
  formatUserFacingStage,
  formatUserFacingStageLabel,
  formatUserFacingStatus,
  formatUserFacingStatusLabel,
} from '../src/user-facing-errors.js'

const RAW_MARKER = 'SYNTHETIC_RAW_BACKEND_DETAIL'
const SECRET_URL = 'https://secret.example.invalid/internal'
const CHINESE_FALLBACK = /[\u4e00-\u9fff]/
const GUIDANCE = /重试|管理员|检查|刷新|登录|权限|不存在|已存在|等待|必须|请/

function assertLocalized(message, forbidden = [RAW_MARKER, SECRET_URL]) {
  assert.match(message, CHINESE_FALLBACK)
  assert.match(message, GUIDANCE)
  for (const value of forbidden) {
    assert.equal(message.includes(value), false, `raw detail leaked: ${value}`)
  }
}

test('known status and backend details map to actionable Chinese messages', () => {
  const cases = [
    {
      error: { status: 401, message: 'Business login required' },
      expected: /登录状态已失效，请重新登录/,
    },
    {
      error: { status: 403, message: 'insufficient business role' },
      expected: /当前账号无权执行该操作/,
    },
    {
      error: { status: 404, message: 'user not found' },
      expected: /未找到该用户/,
    },
    {
      error: { status: 409, message: 'username already exists' },
      expected: /用户名已存在/,
    },
    {
      error: { status: 422, message: 'a review note is required when rejecting a scenario template' },
      expected: /拒绝场景版本时必须填写审核理由/,
    },
    {
      error: { status: 422, message: 'use the submission and review operations for this template state' },
      expected: /当前模板状态不允许该操作/,
    },
    {
      error: { status: 429, message: 'too many login attempts' },
      expected: /操作过于频繁/,
    },
    {
      error: { status: 503, message: RAW_MARKER },
      expected: /服务暂时不可用，请稍后重试/,
    },
    {
      error: { message: 'current password is invalid' },
      expected: /当前密码不正确/,
    },
    {
      error: { message: 'session not found' },
      expected: /未找到该会话/,
    },
    {
      error: { message: 'scenario template not found' },
      expected: /未找到该场景模板/,
    },
    {
      error: {
        status: 403,
        message: 'scenario template review separation is enabled: the submitter cannot review this submission',
      },
      expected: /四眼原则/,
    },
    {
      error: { status: 422, message: 'password must be between 12 and 1024 characters' },
      expected: /新密码长度必须为 12 至 1024 个字符/,
    },
    {
      error: Object.assign(new Error(RAW_MARKER), { name: 'TimeoutError' }),
      expected: /请求超时/,
    },
    {
      error: new TypeError(`Failed to fetch ${RAW_MARKER}`),
      expected: /无法连接服务，请检查网络后重试/,
    },
  ]

  for (const caseItem of cases) {
    const message = formatUserFacingError(caseItem.error)
    assert.match(message, caseItem.expected)
    assertLocalized(message, [RAW_MARKER, SECRET_URL, 'insufficient business role', 'review separation'])
  }
})

test('unknown errors fall back to Chinese guidance without exposing raw text', () => {
  for (const error of [
    new Error(`${RAW_MARKER} ${SECRET_URL}`),
    { status: 418, message: `${RAW_MARKER} ${SECRET_URL}` },
    `${RAW_MARKER} ${SECRET_URL}`,
    null,
    undefined,
    {},
    new Error(''),
  ]) {
    const message = formatUserFacingError(error)
    assertLocalized(message, [RAW_MARKER, SECRET_URL, 'Failed to fetch'])
  }

  assert.equal(
    formatUserFacingError(new Error(RAW_MARKER), '保存失败，请稍后重试。'),
    '保存失败，请稍后重试。',
  )
  const prefixed = formatUserFacingError(
    { status: 403, message: RAW_MARKER },
    { prefix: '保存失败' },
  )
  assert.match(prefixed, /^保存失败：当前账号无权执行该操作/)
  assert.equal(prefixed.includes(RAW_MARKER), false)
  const fallbackWithPrefix = formatUserFacingError(
    new Error(RAW_MARKER),
    { prefix: '保存失败', fallback: '请稍后重试。' },
  )
  assert.equal(fallbackWithPrefix, '保存失败：请稍后重试。')

  const localChinese = '场景快照筛选值无效'
  assert.equal(formatUserFacingError(new Error(localChinese)), localChinese)
  assert.equal(
    formatUserFacingError(new Error('字段必须是 JSON 对象'), { prefix: '字段格式无效' }),
    '字段格式无效：字段必须是 JSON 对象',
  )
  assert.match(
    formatUserFacingError(new SyntaxError('Unexpected token < in JSON'), { prefix: '字段格式无效' }),
    /^字段格式无效：JSON 解析失败/,
  )
})

test('known status and stage labels stay Chinese and unknown values never leak raw English', () => {
  assert.equal(formatUserFacingStatus('approved'), '已通过')
  assert.equal(formatUserFacingStatus('failed'), '处理失败')
  assert.equal(formatUserFacingStatus('queued'), '排队中')
  assert.equal(formatUserFacingStatus('ingested'), '已写入')
  assert.equal(formatUserFacingStatusLabel('review'), '待审核')

  const unknownStatus = 'SYNTHETIC_UNKNOWN_STATUS'
  assert.equal(formatUserFacingStatus(unknownStatus), '状态待确认')
  assert.equal(formatUserFacingStatus(unknownStatus).includes(unknownStatus), false)
  assert.equal(formatUserFacingStatus(''), '状态待确认')
  assert.equal(formatUserFacingStatus(undefined), '状态待确认')

  assert.equal(formatUserFacingStage('document_ingestion'), '写入图谱')
  assert.equal(formatUserFacingStage('extraction'), '图谱抽取')
  assert.equal(formatUserFacingStage('question_generation'), '生成问题')
  assert.equal(formatUserFacingStageLabel('retry_wait'), '等待自动重试')

  const unknownStage = 'SYNTHETIC_UNKNOWN_STAGE'
  assert.equal(formatUserFacingStage(unknownStage), '阶段待确认')
  assert.equal(formatUserFacingStage(unknownStage).includes(unknownStage), false)
  assert.equal(formatUserFacingStage(''), '阶段待确认')
  assert.equal(formatUserFacingStage(undefined), '阶段待确认')

  for (const prototypeName of ['toString', 'constructor', '__proto__', 'hasOwnProperty', 'valueOf']) {
    assert.equal(formatUserFacingStatus(prototypeName), '状态待确认')
    assert.equal(formatUserFacingStage(prototypeName), '阶段待确认')
  }
})

test('workspace display paths use the centralized fallback and hide unknown status and stage values', () => {
  const mainSource = workspaceSource
  const errorsSource = readFileSync(new URL('../src/user-facing-errors.js', import.meta.url), 'utf8')
  const accountSessionActionsSource = readFileSync(
    new URL('../src/account-session-actions.js', import.meta.url),
    'utf8',
  )

  assert.match(errorsSource, /export function formatUserFacingError\(/)
  assert.match(errorsSource, /export function formatUserFacingStatus\(/)
  assert.match(errorsSource, /export function formatUserFacingStage\(/)
  assert.doesNotMatch(mainSource, /\$\{error\.message\}/)
  assert.doesNotMatch(mainSource, /error\.message\b/)
  assert.doesNotMatch(accountSessionActionsSource, /\$\{error\.message\}/)
  assert.doesNotMatch(accountSessionActionsSource, /error\.message\b/)
  assert.doesNotMatch(mainSource, /statusAppearance\[status\] \?\? \[status/)
  assert.doesNotMatch(mainSource, /JOB_STAGE_LABELS\[job\.stage\]/)
  assert.doesNotMatch(mainSource, /statusLabels\[detail\.(?:chunk_status|page_status)\] \?\?/)
  assert.doesNotMatch(mainSource, /statusLabels\[event\.event_type\] \?\? event\.stage/)

  for (const [source, start, end, label] of [
    [mainSource, 'async function saveUser(event)', 'async function toggleUserActive(user)', 'user management'],
    [accountSessionActionsSource, 'function reloadSessions()', 'async function revokeOwnSession(', 'session loading'],
    [accountSessionActionsSource, 'async function revokeOwnSession(', 'async function revokeOtherSessions(', 'session revocation'],
    [mainSource, 'async function publishScenario(', 'async function submitScenarioForReview(', 'scenario publishing'],
    [mainSource, 'async function submitScenarioForReview(', 'function openScenarioReview(', 'scenario review submission'],
  ]) {
    const bodyStart = source.indexOf(start)
    const bodyEnd = source.indexOf(end, bodyStart + start.length)
    assert.ok(bodyStart >= 0 && bodyEnd > bodyStart, `missing ${label} body`)
    const body = source.slice(bodyStart, bodyEnd)
    assert.ok(body.includes('formatUserFacingError('), `${label} must format failures`)
  }

  assert.match(mainSource, /function StatusTag[\s\S]*?formatUserFacingStatus\(key\)/)
  assert.match(mainSource, /function describeJobStage[\s\S]*?formatUserFacingStage\(rawStage\)/)
  assert.match(mainSource, /function describeJobEvent[\s\S]*?formatUserFacingStatus\(detail\.chunk_status\)/)
  assert.match(mainSource, /function describeJobEvent[\s\S]*?formatUserFacingStage\(stageKey\)/)
})
