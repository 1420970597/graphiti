import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { formatUserFacingError } from '../src/user-facing-errors.js'

const mainSource = workspaceSource
const epochGuard = 'if (sessionEpoch.current !== epoch) return'
const epochSettlementPattern = 'if \\(sessionEpoch\\.current === epoch\\)'

function flowBody(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function indexAfter(source, marker, offset = 0) {
  const index = source.indexOf(marker, offset)
  assert.ok(index >= offset, `missing marker after offset ${offset}: ${marker}`)
  return index
}

// A flow that settles after an await must first prove it still belongs to the
// session that started it. Otherwise a delayed request from account A can
// write A's list, error, notification, dialog or loading flag into account B.
function assertSessionScopedSettlement(body, {
  label,
  awaitCall,
  followUpCall,
  staleWrites = [],
  staleCatchWrites = [],
  finallyPattern,
  guardPattern = epochGuard,
  catchGuardPattern = guardPattern,
}) {
  assert.match(body, /const epoch = sessionEpoch\.current/, `${label}: captures the session epoch before acting`)
  const awaitAt = indexAfter(body, awaitCall)
  const guardAt = indexAfter(body, guardPattern, awaitAt)
  const followUpAt = indexAfter(body, followUpCall, awaitAt)
  assert.ok(guardAt < followUpAt, `${label}: a stale settlement must not start ${followUpCall}`)
  for (const write of staleWrites) {
    const writeAt = indexAfter(body, write, awaitAt)
    assert.ok(guardAt < writeAt, `${label}: a stale settlement must not run ${write}`)
  }

  const catchAt = indexAfter(body, 'catch (error)', awaitAt)
  const catchGuardAt = indexAfter(body, catchGuardPattern, catchAt)
  for (const write of staleCatchWrites) {
    const writeAt = indexAfter(body, write, catchAt)
    assert.ok(catchGuardAt < writeAt, `${label}: a stale failure must not run ${write}`)
  }

  const finallyAt = indexAfter(body, 'finally {', catchAt)
  assert.match(
    body.slice(finallyAt),
    finallyPattern,
    `${label}: finally must only settle loading state owned by the same session`,
  )
}

test('scenario save separates the mutation settlement from its list refresh', () => {
  const body = flowBody('async function saveScenario(event)', 'async function publishScenario(')
  assert.match(body, /const epoch = sessionEpoch\.current/)
  const createAt = indexAfter(body, 'await scenariosApi.createVersion(')
  const guardAt = indexAfter(body, 'if (!isCurrentSave()) return', createAt)
  const closeAt = indexAfter(body, 'setScenarioDialog(null)', createAt)
  const clearAt = indexAfter(body, "updateScenarioSearch('')", createAt)
  assert.ok(guardAt < closeAt)
  assert.ok(guardAt < clearAt)
  assert.match(
    body,
    /await loadScenarios\(\{ query: '', offset: 0, errorPrefix: '场景列表刷新失败' \}\)/,
  )
  // The list failure belongs to the page-level scenario state. It must not be
  // written back into a dialog that the successful mutation already closed.
  const refreshAt = body.indexOf('await loadScenarios(')
  assert.ok(refreshAt > clearAt)
  assert.doesNotMatch(body.slice(refreshAt), /setScenarioError/)
  assert.match(
    body,
    /if \(settleDialogOperation\(scenarioSaveOperation\.current, operation, sessionEpoch\.current\)\) \{\s*setScenarioSaving\(false\)/,
  )
  // The operation token is only current for the dialog instance and session
  // epoch that started it, not just for the epoch alone.
  assert.match(
    body,
    /const isCurrentSave = \(\) => isCurrentDialogOperation\(\s*scenarioSaveOperation\.current,\s*operation,\s*sessionEpoch\.current,?\s*\)/,
  )
})

test('scenario publish guards the publish settlement before refreshing the list', () => {
  const body = flowBody('async function publishScenario(', 'async function submitScenarioForReview(')
  assertSessionScopedSettlement(body, {
    label: 'publishScenario',
    awaitCall: 'await scenariosApi.publish(templateId, version)',
    followUpCall: "await scenariosApi.list(scenarioSearch.trim(), '', {",
    staleWrites: ['setScenarios('],
    staleCatchWrites: ["notify('danger', formatUserFacingError(error, { prefix: '发布失败' }))"],
    finallyPattern: new RegExp(`${epochSettlementPattern} setScenarioAction\\(''\\)`),
  })
})

test('scenario submit-for-review guards the submit settlement before refreshing the list', () => {
  const body = flowBody('async function submitScenarioForReview(', 'function openScenarioReview(')
  assertSessionScopedSettlement(body, {
    label: 'submitScenarioForReview',
    awaitCall: 'await scenariosApi.submitForReview(templateId, version)',
    followUpCall: "await scenariosApi.list(scenarioSearch.trim(), '', {",
    staleWrites: ['setScenarios('],
    staleCatchWrites: ["notify('danger', formatUserFacingError(error, { prefix: '提交审核失败' }))"],
    finallyPattern: new RegExp(`${epochSettlementPattern} setScenarioAction\\(''\\)`),
  })
})

test('scenario review guards the decision settlement before closing or reloading', () => {
  const body = flowBody('async function decideScenarioReview(approved)', 'async function loadScenarioDiff(')
  assertSessionScopedSettlement(body, {
    label: 'decideScenarioReview',
    awaitCall: 'await scenariosApi.review(',
    followUpCall: 'await reloadScenarios()',
    staleWrites: ['setScenarioReviewDialog(null)', "setScenarioReviewNote('')"],
    staleCatchWrites: ["setScenarioReviewError(formatUserFacingError(error, { prefix: '场景审核提交失败' }))"],
    finallyPattern: new RegExp(`${epochSettlementPattern} setScenarioReviewSaving\\(false\\)`),
  })
})

for (const oldRequestFails of [false, true]) {
  test(`scenario diff ignores a previous session's ${oldRequestFails ? 'error' : 'result'} for the same versions`, async () => {
    const body = flowBody('async function loadScenarioDiff(', 'function requestDeactivateScenario(')
    const sessionEpoch = { current: 0 }
    const requests = []
    const scenariosApi = {
      diff: () => new Promise((resolve, reject) => requests.push({ resolve, reject })),
    }
    let dialog = null
    const setScenarioDiff = (update) => {
      dialog = typeof update === 'function' ? update(dialog) : update
    }
    const loadScenarioDiff = new Function(
      'scenariosApi', 'sessionEpoch', 'setScenarioDiff', 'formatUserFacingError',
      `${body}\nreturn loadScenarioDiff`,
    )(scenariosApi, sessionEpoch, setScenarioDiff, formatUserFacingError)

    const previous = loadScenarioDiff('sample-template', '上一会话', 1, 2)
    sessionEpoch.current += 1
    setScenarioDiff(null)
    const current = loadScenarioDiff('sample-template', '当前会话', 1, 2)

    if (oldRequestFails) requests[0].reject(new Error('previous request failed'))
    else requests[0].resolve({ changes: [{ path: 'previous' }] })
    await previous

    assert.equal(dialog.name, '当前会话')
    assert.equal(dialog.loading, true)
    assert.equal(dialog.error, '')
    assert.deepEqual(dialog.changes, [])

    requests[1].resolve({ changes: [{ path: 'current' }] })
    await current
    assert.equal(dialog.loading, false)
    assert.deepEqual(dialog.changes, [{ path: 'current' }])
  })
}

test('user save guards the create/update settlement before closing or reloading', () => {
  const body = flowBody('async function saveUser(event)', 'async function toggleUserActive(')
  assertSessionScopedSettlement(body, {
    label: 'saveUser',
    awaitCall: 'await usersApi.update(editingUserId, payload)',
    followUpCall: 'reloadUsers()',
    staleWrites: ['setUserDialog(null)'],
    staleCatchWrites: ["setUserError(formatUserFacingError(error, { prefix: '保存用户失败' }))"],
    finallyPattern: new RegExp(`${epochSettlementPattern} setUserSaving\\(false\\)`),
  })
})

test('user active toggle guards the update settlement before reloading', () => {
  const body = flowBody('async function toggleUserActive(user)', 'function invalidateSessionRequests(')
  assertSessionScopedSettlement(body, {
    label: 'toggleUserActive',
    awaitCall: 'await usersApi.update(user.user_id, { is_active: !user.is_active })',
    followUpCall: 'reloadUsers()',
    staleCatchWrites: ['setUsersState({ loading: false, error: formatUserFacingError(error) })'],
    finallyPattern: new RegExp(`${epochSettlementPattern} setUserSaving\\(false\\)`),
  })
})

test('export revoke guards the revoke settlement before closing or reloading', () => {
  const body = flowBody('async function revokeExportRecord(event)', 'async function login(event)')
  assertSessionScopedSettlement(body, {
    label: 'revokeExportRecord',
    awaitCall: 'await datasetsApi.revokeExport(',
    followUpCall: 'if (revoked) await reloadExportHistory()',
    staleWrites: ['setExportRevokeTarget(null)', "setExportRevokeReason('')"],
    staleCatchWrites: ["setExportRevokeError(formatUserFacingError(error, { prefix: '撤销导出失败' }))"],
    guardPattern: 'if (!isCurrentRevoke()) return',
    catchGuardPattern: 'if (isCurrentRevoke())',
    finallyPattern: /if \(settleDialogOperation\(exportRevokeOperation\.current, operation, sessionEpoch\.current\)\) \{\s*setExportRevokeSaving\(false\)/,
  })
})

test('scenario and export revoke dialogs block implicit close while their save runs', () => {
  assert.match(
    mainSource,
    /scenarioDialog && <Modal[^\n]*closeDisabled=\{scenarioSaving\}/,
  )
  assert.match(
    mainSource,
    /exportRevokeTarget && <Modal[^\n]*closeDisabled=\{exportRevokeSaving\}/,
  )
})
