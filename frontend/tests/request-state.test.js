import assert from 'node:assert/strict'
import test from 'node:test'

import {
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
