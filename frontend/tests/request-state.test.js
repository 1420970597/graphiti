import assert from 'node:assert/strict'
import test from 'node:test'

import {
  abortActiveRequest,
  beginAbortableRequest,
  beginRequest,
  createRequestState,
  invalidateRequest,
  isCurrentRequest,
  settleRequest,
} from '../src/request-state.js'

test('only the latest request for the same session and key may settle', () => {
  const state = createRequestState()
  const first = beginRequest(state, { sessionEpoch: 1, key: 'scenario-a' })
  const second = beginRequest(state, { sessionEpoch: 1, key: 'scenario-a' })

  assert.notEqual(first, second)
  assert.equal(isCurrentRequest(state, first, { sessionEpoch: 1, key: 'scenario-a' }), false)
  assert.equal(settleRequest(state, first, { sessionEpoch: 1, key: 'scenario-a' }), false)
  assert.equal(isCurrentRequest(state, second, { sessionEpoch: 1, key: 'scenario-a' }), true)
  assert.equal(settleRequest(state, second, { sessionEpoch: 1, key: 'scenario-a' }), true)
  assert.equal(settleRequest(state, second, { sessionEpoch: 1, key: 'scenario-a' }), false)
})

test('a request is stale after its query, session, or workspace is replaced', () => {
  const state = createRequestState()
  const queryBound = beginRequest(state, { sessionEpoch: 4, key: 'old query' })
  assert.equal(isCurrentRequest(state, queryBound, { sessionEpoch: 4, key: 'new query' }), false)
  assert.equal(isCurrentRequest(state, queryBound, { sessionEpoch: 5, key: 'old query' }), false)
  assert.equal(isCurrentRequest(state, queryBound, { sessionEpoch: 4, key: 'old query' }), true)

  invalidateRequest(state)
  assert.equal(isCurrentRequest(state, queryBound, { sessionEpoch: 4, key: 'old query' }), false)
  const nextSession = beginRequest(state, { sessionEpoch: 5, key: 'old query' })
  assert.equal(isCurrentRequest(state, nextSession, { sessionEpoch: 5, key: 'old query' }), true)
})

test('independent request owners do not settle each other', () => {
  const history = createRequestState()
  const action = createRequestState()
  const historyToken = beginRequest(history, { sessionEpoch: 2, key: '' })
  const actionToken = beginRequest(action, { sessionEpoch: 2, key: 'export-b' })

  assert.equal(settleRequest(history, actionToken, { sessionEpoch: 2, key: 'export-b' }), false)
  assert.equal(settleRequest(action, historyToken, { sessionEpoch: 2, key: '' }), false)
  assert.equal(isCurrentRequest(history, historyToken, { sessionEpoch: 2, key: '' }), true)
  assert.equal(isCurrentRequest(action, actionToken, { sessionEpoch: 2, key: 'export-b' }), true)
})

test('superseding and invalidating requests abort their controllers', () => {
  const state = createRequestState()
  const first = new AbortController()
  const firstToken = beginRequest(state, { sessionEpoch: 1, key: 'search', controller: first })
  assert.equal(first.signal.aborted, false)

  const second = new AbortController()
  const secondToken = beginRequest(state, { sessionEpoch: 1, key: 'search', controller: second })
  assert.equal(first.signal.aborted, true)
  assert.equal(second.signal.aborted, false)
  assert.equal(isCurrentRequest(state, firstToken, { sessionEpoch: 1, key: 'search' }), false)
  assert.equal(settleRequest(state, firstToken, { sessionEpoch: 1, key: 'search' }), false)

  invalidateRequest(state)
  assert.equal(second.signal.aborted, true)
  assert.equal(state.active, null)
  assert.equal(settleRequest(state, secondToken, { sessionEpoch: 1, key: 'search' }), false)
})

test('abortable requests bind a fresh controller and explicit abort clears only the active token', () => {
  const state = createRequestState()
  const first = beginAbortableRequest(state, { sessionEpoch: 2, key: 'tasks' })
  assert.equal(first.signal instanceof AbortSignal, true)
  assert.equal(first.signal.aborted, false)

  const second = beginAbortableRequest(state, { sessionEpoch: 2, key: 'tasks' })
  assert.equal(first.signal.aborted, true)
  assert.equal(second.signal.aborted, false)
  assert.equal(settleRequest(state, first.token, { sessionEpoch: 2, key: 'tasks' }), false)

  assert.equal(abortActiveRequest(state), true)
  assert.equal(second.signal.aborted, true)
  assert.equal(abortActiveRequest(state), false)
  assert.equal(isCurrentRequest(state, second.token, { sessionEpoch: 2, key: 'tasks' }), true)
  assert.equal(settleRequest(state, second.token, { sessionEpoch: 2, key: 'tasks' }), true)
})
