import assert from 'node:assert/strict'
import test from 'node:test'
import {
  beginDialogOperation,
  createDialogOperationState,
  invalidateDialogOperation,
  isCurrentDialogOperation,
  settleDialogOperation,
} from '../src/dialog-operation-state.js'

function createDeferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

// Mirrors the settlement shape used by the save handlers: start one operation,
// apply success/failure only while its token is current, and reset the saving
// flag only when the token still owns the dialog.
function createDialogHarness() {
  const state = createDialogOperationState()
  const events = []
  let sessionEpoch = 1

  async function submit(outcome) {
    const token = beginDialogOperation(state, sessionEpoch)
    if (!token) {
      events.push('duplicate-ignored')
      return
    }
    events.push('saving')
    try {
      const value = await outcome
      if (!isCurrentDialogOperation(state, token, sessionEpoch)) return
      events.push(`success:${value}`)
      events.push('closed')
    } catch (error) {
      if (!isCurrentDialogOperation(state, token, sessionEpoch)) return
      events.push(`error:${error.message}`)
    } finally {
      if (settleDialogOperation(state, token, sessionEpoch)) events.push('saving-reset')
    }
  }

  return {
    events,
    submit,
    reopen() {
      invalidateDialogOperation(state)
      events.push('reopened')
    },
    logout() {
      sessionEpoch += 1
      invalidateDialogOperation(state)
      events.push('logout')
    },
  }
}

test('a second submit is rejected synchronously while the same operation is in flight', async () => {
  const harness = createDialogHarness()
  const first = createDeferred()
  const firstRun = harness.submit(first.promise)
  await harness.submit(Promise.resolve('second'))

  assert.deepEqual(harness.events, ['saving', 'duplicate-ignored'])

  first.resolve('first')
  await firstRun
  assert.deepEqual(harness.events, ['saving', 'duplicate-ignored', 'success:first', 'closed', 'saving-reset'])
})

test('late success from a superseded dialog cannot close or reset the reopened dialog', async () => {
  const harness = createDialogHarness()
  const oldSave = createDeferred()
  const oldRun = harness.submit(oldSave.promise)

  harness.reopen()
  const newSave = createDeferred()
  const newRun = harness.submit(newSave.promise)

  oldSave.resolve('old')
  await oldRun
  assert.deepEqual(harness.events, ['saving', 'reopened', 'saving'])

  newSave.resolve('new')
  await newRun
  assert.deepEqual(harness.events, [
    'saving', 'reopened', 'saving', 'success:new', 'closed', 'saving-reset',
  ])
})

test('late failure from a superseded dialog cannot write an error into the reopened dialog', async () => {
  const harness = createDialogHarness()
  const oldSave = createDeferred()
  const oldRun = harness.submit(oldSave.promise)

  harness.reopen()
  const newSave = createDeferred()
  const newRun = harness.submit(newSave.promise)

  oldSave.reject(new Error('old failure'))
  await oldRun
  assert.deepEqual(harness.events, ['saving', 'reopened', 'saving'])

  newSave.reject(new Error('new failure'))
  await newRun
  assert.deepEqual(harness.events, [
    'saving', 'reopened', 'saving', 'error:new failure', 'saving-reset',
  ])
})

test('settlements from the previous session are ignored after logout and login', async () => {
  const harness = createDialogHarness()
  const oldSave = createDeferred()
  const oldRun = harness.submit(oldSave.promise)

  harness.logout()
  const newSave = createDeferred()
  const newRun = harness.submit(newSave.promise)

  oldSave.resolve('old session')
  await oldRun
  assert.deepEqual(harness.events, ['saving', 'logout', 'saving'])

  newSave.resolve('new session')
  await newRun
  assert.deepEqual(harness.events, [
    'saving', 'logout', 'saving', 'success:new session', 'closed', 'saving-reset',
  ])
})

test('settlement is bound to the originating token and session epoch', () => {
  const state = createDialogOperationState()
  const first = beginDialogOperation(state, 1)

  assert.ok(first)
  assert.equal(beginDialogOperation(state, 1), null)
  assert.equal(isCurrentDialogOperation(state, first, 1), true)
  assert.equal(isCurrentDialogOperation(state, first, 2), false)
  assert.equal(settleDialogOperation(state, first, 2), false)
  assert.equal(settleDialogOperation(state, first, 1), true)
  assert.equal(settleDialogOperation(state, first, 1), false)

  const second = beginDialogOperation(state, 1)
  assert.ok(second)
  assert.notEqual(second, first)
  assert.equal(isCurrentDialogOperation(state, first, 1), false)
  invalidateDialogOperation(state)
  assert.equal(isCurrentDialogOperation(state, second, 1), false)
  assert.ok(beginDialogOperation(state, 1))
})
