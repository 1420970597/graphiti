import assert from 'node:assert/strict'
import test from 'node:test'
import { nextCandidateCompletionId } from '../src/scoring-candidates.js'

function appendCandidate(rows) {
  return [
    ...rows,
    { completion_id: nextCandidateCompletionId(rows), answer: '', think: '' },
  ]
}

test('deleting a middle candidate then adding derives a currently unused candidate ID', () => {
  const rows = [
    { completion_id: 'candidate-a', answer: 'Synthetic answer A', think: '' },
    { completion_id: 'candidate-b', answer: 'Synthetic answer B', think: '' },
    { completion_id: 'candidate-3', answer: 'Synthetic answer C', think: '' },
    { completion_id: 'candidate-4', answer: 'Synthetic answer D', think: '' },
  ]

  const withoutMiddle = rows.filter((_, index) => index !== 1)
  assert.deepEqual(
    withoutMiddle.map((candidate) => candidate.completion_id),
    ['candidate-a', 'candidate-3', 'candidate-4'],
  )

  const appended = appendCandidate(withoutMiddle)
  assert.deepEqual(
    appended.map((candidate) => candidate.completion_id),
    ['candidate-a', 'candidate-3', 'candidate-4', 'candidate-5'],
  )
  assert.equal(appended[0], rows[0])
  assert.equal(appended[1], rows[2])
  assert.equal(appended[2], rows[3])
  assert.equal(appended[3].answer, '')
  assert.equal(appended[3].think, '')
  assert.equal(
    new Set(appended.map((candidate) => candidate.completion_id.trim())).size,
    appended.length,
  )
})

test('derived ID skips whitespace-padded imported and edited completion IDs', () => {
  const imported = [
    { completion_id: 'candidate-a', answer: 'Synthetic answer A', think: '' },
    { completion_id: ' candidate-3 ', answer: 'Synthetic answer B', think: '' },
  ]
  assert.equal(nextCandidateCompletionId(imported), 'candidate-4')
  assert.equal(imported[1].completion_id, ' candidate-3 ')

  const edited = [
    { completion_id: 'candidate-a', answer: 'Synthetic answer A', think: '' },
    { completion_id: ' candidate-4 ', answer: 'Synthetic answer B', think: '' },
    { completion_id: 'candidate-5', answer: 'Synthetic answer C', think: '' },
  ]
  assert.equal(nextCandidateCompletionId(edited), 'candidate-6')

  const appended = appendCandidate(edited)
  const submittedIds = appended.map((candidate) => candidate.completion_id.trim())
  assert.deepEqual(submittedIds, ['candidate-a', 'candidate-4', 'candidate-5', 'candidate-6'])
  assert.equal(new Set(submittedIds).size, submittedIds.length)
  assert.equal(appended[1], edited[1])
})

test('default candidate IDs continue the existing sequence without colliding', () => {
  const rows = [
    { completion_id: 'candidate-a', answer: 'Synthetic answer A', think: '' },
    { completion_id: 'candidate-b', answer: 'Synthetic answer B', think: '' },
  ]
  assert.equal(nextCandidateCompletionId(rows), 'candidate-3')
  assert.deepEqual(appendCandidate(rows).map((candidate) => candidate.completion_id), [
    'candidate-a',
    'candidate-b',
    'candidate-3',
  ])
})
