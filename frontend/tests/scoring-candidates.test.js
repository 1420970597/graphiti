import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  MAX_SCORING_CANDIDATES,
  MIN_SCORING_CANDIDATES,
  appendScoringCandidate,
  buildScoringCandidates,
  createInitialScoringCandidates,
  createScoringCandidatesFromCompletions,
  nextScoringCompletionId,
  removeScoringCandidate,
  updateScoringCandidate,
} from '../src/scoring-candidates.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

test('removing a middle candidate and adding another keeps completion IDs unique and existing rows intact', () => {
  const rows = createScoringCandidatesFromCompletions([
    { completion_id: 'candidate-a', answer: 'Synthetic answer A', think: '' },
    { completion_id: 'candidate-b', answer: 'Synthetic answer B', think: '' },
    { completion_id: 'candidate-3', answer: 'Synthetic answer C', think: '' },
  ])

  const withoutMiddle = removeScoringCandidate(rows, 1)
  assert.deepEqual(withoutMiddle.map((item) => item.completion_id), ['candidate-a', 'candidate-3'])
  assert.equal(withoutMiddle[0], rows[0])
  assert.equal(withoutMiddle[1], rows[2])
  assert.equal(nextScoringCompletionId(withoutMiddle), 'candidate-4')

  const appended = appendScoringCandidate(withoutMiddle)
  assert.deepEqual(
    appended.map((item) => item.completion_id),
    ['candidate-a', 'candidate-3', 'candidate-4'],
  )
  assert.equal(new Set(appended.map((item) => item.completion_id)).size, appended.length)
  assert.equal(appended[0], rows[0])
  assert.equal(appended[1], rows[2])
  assert.equal(appended[2].answer, '')
  assert.equal(appended[2].think, '')
  assert.equal(appended[2].row_key.startsWith('scoring-candidate-row-'), true)
  assert.equal(new Set(appended.map((item) => item.row_key)).size, appended.length)
})

test('generated IDs avoid editable and imported completion IDs without changing saved row values', () => {
  const rows = createScoringCandidatesFromCompletions([
    { completion_id: 'candidate-a', answer: 'Synthetic A', think: '' },
    { completion_id: ' candidate-3 ', answer: 'Synthetic C', think: '' },
    { completion_id: 'candidate-4', answer: 'Synthetic D', think: '' },
  ])
  assert.deepEqual(
    rows.map((item) => item.completion_id),
    ['candidate-a', ' candidate-3 ', 'candidate-4'],
  )

  const appended = appendScoringCandidate(rows)
  assert.deepEqual(
    appended.map((item) => item.completion_id),
    ['candidate-a', ' candidate-3 ', 'candidate-4', 'candidate-5'],
  )
  assert.equal(appended[1], rows[1])
  assert.equal(new Set(buildScoringCandidates(appended).map((item) => item.completion_id)).size, 4)

  const initial = createInitialScoringCandidates()
  const edited = updateScoringCandidate(initial, 0, 'completion_id', 'candidate-3')
  assert.equal(edited[0].row_key, initial[0].row_key)
  assert.equal(edited[1], initial[1])
  const editedThenAppended = appendScoringCandidate(edited)
  assert.deepEqual(
    editedThenAppended.map((item) => item.completion_id),
    ['candidate-3', 'candidate-b', 'candidate-4'],
  )
  assert.equal(editedThenAppended[0].row_key, initial[0].row_key)
  assert.equal(editedThenAppended[1].row_key, initial[1].row_key)
})

test('candidate rows keep the 2-to-20 form limits and preserve existing ordering', () => {
  const initial = createInitialScoringCandidates()
  assert.equal(initial.length, MIN_SCORING_CANDIDATES)
  assert.equal(removeScoringCandidate(initial, 0), initial)
  assert.equal(removeScoringCandidate(initial, 5), initial)

  let rows = initial
  while (rows.length < MAX_SCORING_CANDIDATES) {
    const next = appendScoringCandidate(rows)
    assert.equal(next.length, rows.length + 1)
    assert.equal(next[next.length - 1].completion_id.startsWith('candidate-'), true)
    rows = next
  }
  assert.equal(rows.length, MAX_SCORING_CANDIDATES)
  assert.equal(new Set(rows.map((item) => item.completion_id)).size, MAX_SCORING_CANDIDATES)
  assert.equal(appendScoringCandidate(rows), rows)

  const reduced = removeScoringCandidate(rows, 1)
  assert.equal(reduced.length, MAX_SCORING_CANDIDATES - 1)
  assert.deepEqual(reduced.map((item) => item.row_key), rows.filter((_, index) => index !== 1).map((item) => item.row_key))
  const readded = appendScoringCandidate(reduced)
  assert.equal(readded.length, MAX_SCORING_CANDIDATES)
  assert.equal(new Set(readded.map((item) => item.completion_id)).size, MAX_SCORING_CANDIDATES)
})

test('submission payload keeps row order, trims fields, and omits blank think values', () => {
  const rows = createScoringCandidatesFromCompletions([
    { completion_id: ' saved-1 ', answer: ' Synthetic answer A ', think: '  ' },
    { completion_id: 'saved-2', answer: ' Synthetic answer B ', think: ' reasoning ' },
  ])
  const appended = appendScoringCandidate(rows)
  assert.deepEqual(buildScoringCandidates(appended), [
    { completion_id: 'saved-1', answer: 'Synthetic answer A' },
    { completion_id: 'saved-2', answer: 'Synthetic answer B', think: 'reasoning' },
    { completion_id: 'candidate-3', answer: '' },
  ])
  assert.equal(rows[0].completion_id, ' saved-1 ')
})

test('missing saved completions initialize candidates from the final answer and think fields', () => {
  const rows = createScoringCandidatesFromCompletions([], {
    answer: 'Synthetic final answer',
    think: 'Synthetic final reasoning',
  })
  assert.deepEqual(rows.map(({ completion_id, answer, think }) => ({ completion_id, answer, think })), [
    { completion_id: 'candidate-a', answer: 'Synthetic final answer', think: 'Synthetic final reasoning' },
    { completion_id: 'candidate-b', answer: '', think: '' },
  ])
  assert.equal(new Set(rows.map((item) => item.row_key)).size, 2)
})

test('review scoring form uses stable row keys and shared candidate helpers', () => {
  assert.doesNotMatch(mainSource, /candidate-\$\{current\.length \+ 1\}/)
  assert.match(mainSource, /key=\{candidate\.row_key\}/)
  assert.match(mainSource, /disabled=\{candidateInputs\.length >= MAX_SCORING_CANDIDATES\}/)
  assert.match(mainSource, /setCandidateInputs\(\(current\) => appendScoringCandidate\(current\)\)/)
  assert.match(mainSource, /const next = removeScoringCandidate\(candidateInputs, index\)/)
  assert.match(mainSource, /pendingCandidateFocusRowKey\.current = nextFocusRow\?\.row_key \?\? ''/)
  assert.match(mainSource, /candidateCompletionInputs\.current\.get\(rowKey\)\?\.focus\(\)/)
  assert.match(mainSource, /const candidates = buildScoringCandidates\(candidateInputs\)/)
  assert.match(mainSource, /new Set\(candidates\.map\(\(candidate\) => candidate\.completion_id\)\)\.size !== candidates\.length/)
})
