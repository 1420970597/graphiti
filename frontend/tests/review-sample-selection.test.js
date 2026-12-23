import test from 'node:test'
import assert from 'node:assert/strict'
import { preserveReviewSampleSelection } from '../src/review-sample-selection.js'

test('keeps the selected review sample when it remains in the visible list', () => {
  const samples = [{ sample_id: 'sample-1' }, { sample_id: 'sample-2' }]

  assert.equal(preserveReviewSampleSelection(samples, 'sample-2'), 'sample-2')
})

test('selects the first visible review sample when the old selection disappears', () => {
  const samples = [{ sample_id: 'sample-2' }, { sample_id: 'sample-3' }]

  assert.equal(preserveReviewSampleSelection(samples, 'sample-1'), 'sample-2')
})

test('clears review selection when no samples match the filter', () => {
  assert.equal(preserveReviewSampleSelection([], 'sample-1'), '')
})

test('never selects a sample with a placeholder identity', () => {
  const samples = [
    { sample_id: '' },
    { sample_id: 42 },
    { sample_id: 'sample-2' },
  ]
  assert.equal(preserveReviewSampleSelection(samples, ''), 'sample-2')
  assert.equal(preserveReviewSampleSelection([{ sample_id: '' }], ''), '')
  assert.equal(preserveReviewSampleSelection('dirty', 'sample-1'), '')
})
