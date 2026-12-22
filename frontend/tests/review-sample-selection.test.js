import test from 'node:test'
import assert from 'node:assert/strict'
import { filterReviewSamples, preserveReviewSampleSelection } from '../src/review-sample-selection.js'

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

test('filters review samples by question and identifiers without changing status results', () => {
  const samples = [
    { sample_id: 'sample-1', task_id: 'task-a', question: '分析甲舰与乙舰的关系' },
    { sample_id: 'sample-2', task_id: 'task-b', question: '比较丙舰的部署' },
  ]

  assert.deepEqual(filterReviewSamples(samples, '  甲舰 '), [samples[0]])
  assert.deepEqual(filterReviewSamples(samples, 'SAMPLE-2'), [samples[1]])
  assert.deepEqual(filterReviewSamples(samples, 'task-a'), [samples[0]])
  assert.deepEqual(filterReviewSamples(samples, ''), samples)
})
