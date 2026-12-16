import assert from 'node:assert/strict'
import test from 'node:test'
import {
  isCurrentChunkProfileRequest,
  preserveChunkProfileWrite,
} from '../src/chunkProfileState.js'

test('source refresh keeps an active chunk profile write locked', () => {
  const state = { loading: true, operation: 'apply', error: '' }
  assert.equal(preserveChunkProfileWrite(state), state)
})

test('source refresh clears an older preview operation', () => {
  assert.deepEqual(
    preserveChunkProfileWrite({ loading: true, operation: 'preview', error: 'stale' }),
    { loading: false, operation: '', error: '' },
  )
})

test('responses from a prior request or source snapshot are rejected', () => {
  const current = {
    requestId: 3,
    latestRequestId: 3,
    sourceSnapshot: 'new-source',
    latestSourceSnapshot: 'new-source',
  }
  assert.equal(isCurrentChunkProfileRequest(current), true)
  assert.equal(isCurrentChunkProfileRequest({ ...current, requestId: 2 }), false)
  assert.equal(isCurrentChunkProfileRequest({ ...current, sourceSnapshot: 'old-source' }), false)
})
