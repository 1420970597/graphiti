import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import {
  beginDialogOperation,
  createDialogOperationState,
  invalidateDialogOperation,
  isCurrentDialogOperation,
  settleDialogOperation,
} from '../src/dialog-operation-state.js'
import {
  beginRequest,
  createRequestState,
  invalidateRequest,
  isCurrentRequest,
} from '../src/request-state.js'
import { PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH, textLimitError } from '../src/input-limits.js'
import { formatUserFacingError } from '../src/user-facing-errors.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

function flowBody(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

// Mirrors AppContent: React state only changes on the next render, so the
// harness keeps the rendered value fixed while recording setter calls.
function createRevokeHarness() {
  const sessionActionOperation = { current: createDialogOperationState() }
  const sessionEpoch = { current: 1 }
  const events = []
  const revokeCalls = []
  const accountApi = {
    revokeSession: () => {
      const call = deferred()
      revokeCalls.push(call)
      return call.promise
    },
  }
  const body = flowBody('async function revokeOwnSession(', 'async function revokeOtherSessions(')
  const revokeOwnSession = new Function(
    'sessionEpoch', 'sessionAction', 'sessionActionOperation',
    'beginDialogOperation', 'isCurrentDialogOperation', 'settleDialogOperation',
    'setSessionAction', 'accountApi', 'logout', 'reloadSessions', 'notify',
    'formatUserFacingError',
    `${body}\nreturn revokeOwnSession`,
  )(
    sessionEpoch,
    '',
    sessionActionOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    (value) => events.push(value ? `set:${value}` : 'clear'),
    accountApi,
    () => events.push('logout'),
    () => events.push('reload'),
    (variant, text) => events.push(`notify:${variant}:${text}`),
    formatUserFacingError,
  )
  return {
    events,
    revokeCalls,
    sessionEpoch,
    revoke: (session) => revokeOwnSession(session),
  }
}

function createPasswordHarness() {
  const passwordOperation = { current: createDialogOperationState() }
  const sessionEpoch = { current: 1 }
  const events = []
  const changeCalls = []
  const form = {
    values: {
      current_password: 'dummy-current-password',
      new_password: 'dummy-new-password-123',
      confirm_password: 'dummy-new-password-123',
    },
    reset() {
      events.push('reset')
    },
  }
  const accountApi = {
    changePassword: () => {
      const call = deferred()
      changeCalls.push(call)
      return call.promise
    },
  }
  class FakeFormData {
    constructor(target) {
      this.values = target.values
    }

    get(name) {
      return this.values[name] ?? null
    }
  }
  const body = flowBody('async function changeOwnPassword(', 'async function reloadGenerationTemplates(')
  const changeOwnPassword = new Function(
    'sessionEpoch', 'passwordOperation', 'beginDialogOperation', 'isCurrentDialogOperation',
    'settleDialogOperation', 'setPasswordState', 'accountApi', 'reloadSessions', 'FormData',
    'textLimitError', 'PASSWORD_MIN_LENGTH', 'PASSWORD_MAX_LENGTH', 'formatUserFacingError',
    `${body}\nreturn changeOwnPassword`,
  )(
    sessionEpoch,
    passwordOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    (value) => events.push(`state:${value.saving ? 'saving' : value.error ? `error:${value.error}` : value.success ? `success:${value.success}` : 'idle'}`),
    accountApi,
    () => events.push('reload'),
    FakeFormData,
    textLimitError,
    PASSWORD_MIN_LENGTH,
    PASSWORD_MAX_LENGTH,
    formatUserFacingError,
  )
  const event = { preventDefault() {}, currentTarget: form }
  return {
    events,
    changeCalls,
    sessionEpoch,
    submit: () => changeOwnPassword(event),
  }
}

function createSessionsReadHarness() {
  const sessionsRequest = { current: createRequestState() }
  const sessionEpoch = { current: 1 }
  const pageRef = { current: 'account' }
  const listCalls = []
  const applied = []
  const errors = []
  const accountApi = {
    listSessions: () => {
      const call = deferred()
      listCalls.push(call)
      return call.promise
    },
  }
  const body = flowBody('function reloadSessions(', 'async function revokeOwnSession(')
  const reloadSessions = new Function(
    'sessionEpoch', 'sessionsRequest', 'pageRef', 'tokenPresent',
    'shouldLoadAccountSessions', 'beginRequest', 'isCurrentRequest', 'invalidateRequest',
    'setSessions', 'setSessionsState', 'normalizeSessionList', 'accountApi',
    'formatUserFacingError',
    `${body}\nreturn reloadSessions`,
  )(
    sessionEpoch,
    sessionsRequest,
    pageRef,
    true,
    ({ page, tokenPresent }) => page === 'account' && Boolean(tokenPresent),
    beginRequest,
    isCurrentRequest,
    invalidateRequest,
    (value) => applied.push(value),
    (value) => {
      if (value.error) errors.push(value.error)
    },
    (value) => value.sessions,
    accountApi,
    formatUserFacingError,
  )
  return {
    pageRef,
    listCalls,
    applied,
    errors,
    sessionEpoch,
    reloadSessions,
    invalidate() {
      invalidateRequest(sessionsRequest.current)
    },
  }
}

test('a delayed successful current-session revoke cannot log out the newly signed-in account', async () => {
  const harness = createRevokeHarness()
  const pending = harness.revoke({ session_id: 'session-a', current: true })

  // A new login begins before the revoke response arrives.
  harness.sessionEpoch.current = 2
  harness.revokeCalls[0].resolve(null)
  await pending

  assert.deepEqual(harness.events, ['set:session-a'])
})

test('a late revoke failure and finally cannot notify or reset the new session action', async () => {
  const harness = createRevokeHarness()
  const stale = harness.revoke({ session_id: 'session-a', current: false })
  harness.sessionEpoch.current = 2
  harness.revokeCalls[0].reject(new Error('synthetic stale failure'))
  await stale

  assert.deepEqual(harness.events, ['set:session-a'])

  const next = harness.revoke({ session_id: 'session-b', current: false })
  assert.equal(harness.revokeCalls.length, 2)
  harness.revokeCalls[1].resolve(null)
  await next
  assert.deepEqual(harness.events, ['set:session-a', 'set:session-b', 'reload', 'clear'])
})

test('duplicate revoke clicks are rejected synchronously before React re-renders', async () => {
  const harness = createRevokeHarness()
  const first = harness.revoke({ session_id: 'session-a', current: false })
  const second = harness.revoke({ session_id: 'session-b', current: false })

  assert.equal(harness.revokeCalls.length, 1)
  harness.revokeCalls[0].resolve(null)
  await first
  await second
  assert.deepEqual(harness.events, ['set:session-a', 'reload', 'clear'])
})

test('a late password success cannot reset the new account form or post its success message', async () => {
  const harness = createPasswordHarness()
  const pending = harness.submit()

  harness.sessionEpoch.current = 2
  harness.changeCalls[0].resolve(null)
  await pending

  assert.deepEqual(harness.events, ['state:saving'])
})

test('a late password failure cannot overwrite the new account password state', async () => {
  const harness = createPasswordHarness()
  const pending = harness.submit()

  harness.sessionEpoch.current = 2
  harness.changeCalls[0].reject(new Error('synthetic stale password failure'))
  await pending

  assert.deepEqual(harness.events, ['state:saving'])
})

test('same-session password success still resets the form and reports success', async () => {
  const harness = createPasswordHarness()
  const pending = harness.submit()

  harness.changeCalls[0].resolve(null)
  await pending

  assert.deepEqual(harness.events, [
    'state:saving',
    'reset',
    'state:success:密码已更新，其他会话已撤销。',
    'reload',
  ])
})

test('only the latest sessions read may settle, and navigation invalidates it', async () => {
  const harness = createSessionsReadHarness()
  harness.reloadSessions()
  harness.reloadSessions()

  harness.listCalls[0].resolve({ sessions: ['stale-a'] })
  await Promise.resolve()
  assert.deepEqual(harness.applied, [])

  harness.pageRef.current = 'overview'
  harness.listCalls[1].resolve({ sessions: ['stale-b-after-navigation'] })
  await Promise.resolve()
  assert.deepEqual(harness.applied, [])

  harness.pageRef.current = 'account'
  harness.reloadSessions()
  harness.listCalls[2].resolve({ sessions: ['fresh'] })
  await Promise.resolve()
  assert.deepEqual(harness.applied, [['fresh']])
})

test('a sessions read from the previous session epoch is ignored on success and failure', async () => {
  const harness = createSessionsReadHarness()
  harness.reloadSessions()
  harness.sessionEpoch.current = 2
  harness.listCalls[0].resolve({ sessions: ['old-account'] })
  await Promise.resolve()
  assert.deepEqual(harness.applied, [])

  harness.reloadSessions()
  harness.sessionEpoch.current = 3
  harness.listCalls[1].reject(new Error('synthetic old-account failure'))
  await Promise.resolve()
  assert.deepEqual(harness.applied, [])
  assert.deepEqual(harness.errors, [])
})
