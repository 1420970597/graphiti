import assert from 'node:assert/strict'
import test from 'node:test'

import { createAccountSessionActions } from '../src/account-session-actions.js'
import { createDialogOperationState } from '../src/dialog-operation-state.js'
import { PASSWORD_MAX_LENGTH } from '../src/input-limits.js'
import { createRequestState, invalidateRequest } from '../src/request-state.js'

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
  const actions = createAccountSessionActions({
    sessionEpoch,
    sessionsRequest: { current: createRequestState() },
    pageRef: { current: 'account' },
    tokenPresent: true,
    shouldLoadAccountSessions: () => {
      events.push('reload')
      return false
    },
    normalizeSessionList: (value) => value.sessions,
    accountApi,
    setSessions: () => {},
    setSessionsState: () => {},
    setSessionAction: (value) => events.push(value ? `set:${value}` : 'clear'),
    sessionActionOperation,
    passwordOperation: { current: createDialogOperationState() },
    setPasswordState: () => {},
    logout: () => events.push('logout'),
    notify: (variant, text) => events.push(`notify:${variant}:${text}`),
  })
  return {
    events,
    revokeCalls,
    sessionEpoch,
    revoke: (session) => actions.revokeOwnSession(session),
  }
}

function createPasswordHarness(values = {
  current_password: 'dummy-current-password',
  new_password: 'dummy-new-password-123',
  confirm_password: 'dummy-new-password-123',
}) {
  const passwordOperation = { current: createDialogOperationState() }
  const sessionEpoch = { current: 1 }
  const events = []
  const changeCalls = []
  const form = {
    values,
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
  const actions = createAccountSessionActions({
    sessionEpoch,
    sessionsRequest: { current: createRequestState() },
    pageRef: { current: 'account' },
    tokenPresent: true,
    shouldLoadAccountSessions: () => {
      events.push('reload')
      return false
    },
    normalizeSessionList: (value) => value.sessions,
    accountApi,
    setSessions: () => {},
    setSessionsState: () => {},
    setSessionAction: () => {},
    sessionActionOperation: { current: createDialogOperationState() },
    passwordOperation,
    setPasswordState: (value) => events.push(`state:${value.saving ? 'saving' : value.error ? `error:${value.error}` : value.success ? `success:${value.success}` : 'idle'}`),
    logout: () => {},
    notify: () => {},
    FormDataImpl: FakeFormData,
  })
  const event = { preventDefault() {}, currentTarget: form }
  return {
    events,
    changeCalls,
    sessionEpoch,
    submit: () => actions.changeOwnPassword(event),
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
  const actions = createAccountSessionActions({
    sessionEpoch,
    sessionsRequest,
    pageRef,
    tokenPresent: true,
    shouldLoadAccountSessions: ({ page, tokenPresent }) => page === 'account' && Boolean(tokenPresent),
    normalizeSessionList: (value) => value.sessions,
    accountApi,
    setSessions: (value) => applied.push(value),
    setSessionsState: (value) => {
      if (value.error) errors.push(value.error)
    },
    setSessionAction: () => {},
    sessionActionOperation: { current: createDialogOperationState() },
    passwordOperation: { current: createDialogOperationState() },
    setPasswordState: () => {},
    logout: () => {},
    notify: () => {},
  })
  return {
    pageRef,
    listCalls,
    applied,
    errors,
    sessionEpoch,
    reloadSessions: actions.reloadSessions,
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

test('an active revoke failure reports a localized danger message', async () => {
  const harness = createRevokeHarness()
  const pending = harness.revoke({ session_id: 'session-a', current: false })
  harness.revokeCalls[0].reject(new Error('session not found'))
  await pending

  assert.deepEqual(harness.events, [
    'set:session-a',
    'notify:danger:撤销会话失败：未找到该会话，可能已过期或被撤销；请刷新会话列表后重试。',
    'clear',
  ])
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

test('an active password failure reports a localized prefix without raw backend text', async () => {
  const harness = createPasswordHarness()
  const pending = harness.submit()
  harness.changeCalls[0].reject(new Error('current password is invalid'))
  await pending

  assert.deepEqual(harness.events, [
    'state:saving',
    'state:error:修改密码失败：当前密码不正确，请重新输入。',
  ])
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

test('password validation rejects an overlong new password before calling the API', async () => {
  const oversized = 'x'.repeat(PASSWORD_MAX_LENGTH + 1)
  const harness = createPasswordHarness({
    current_password: 'dummy-current-password',
    new_password: oversized,
    confirm_password: oversized,
  })
  await harness.submit()

  assert.equal(harness.changeCalls.length, 0)
  assert.equal(harness.events.length, 1)
  assert.match(
    harness.events[0],
    new RegExp(`^state:error:新密码最多 ${PASSWORD_MAX_LENGTH} 个字符`),
  )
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
