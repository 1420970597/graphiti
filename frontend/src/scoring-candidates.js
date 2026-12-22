export const MIN_SCORING_CANDIDATES = 2
export const MAX_SCORING_CANDIDATES = 20

let scoringCandidateRowSequence = 0

function nextScoringCandidateRowKey() {
  scoringCandidateRowSequence += 1
  return `scoring-candidate-row-${scoringCandidateRowSequence}`
}

function normalizedCompletionId(candidate) {
  return String(candidate?.completion_id ?? '').trim()
}

export function createScoringCandidateInput({
  completion_id = '',
  answer = '',
  think = '',
} = {}) {
  return {
    row_key: nextScoringCandidateRowKey(),
    completion_id: String(completion_id ?? ''),
    answer: String(answer ?? ''),
    think: String(think ?? ''),
  }
}

export function createInitialScoringCandidates({ answer = '', think = '' } = {}) {
  return [
    createScoringCandidateInput({ completion_id: 'candidate-a', answer, think }),
    createScoringCandidateInput({ completion_id: 'candidate-b' }),
  ]
}

export function createScoringCandidatesFromCompletions(completions, fallback = {}) {
  if (Array.isArray(completions) && completions.length) {
    return completions.map((completion) => createScoringCandidateInput({
      completion_id: completion?.completion_id,
      answer: completion?.answer,
      think: completion?.think,
    }))
  }
  return createInitialScoringCandidates(fallback)
}

export function nextScoringCompletionId(candidates) {
  const rows = Array.isArray(candidates) ? candidates : []
  const used = new Set(rows.map(normalizedCompletionId).filter(Boolean))
  let sequence = rows.length + 1
  while (used.has(`candidate-${sequence}`)) sequence += 1
  return `candidate-${sequence}`
}

export function updateScoringCandidate(candidates, index, key, value) {
  const rows = Array.isArray(candidates) ? candidates : []
  return rows.map((candidate, candidateIndex) =>
    candidateIndex === index ? { ...candidate, [key]: value } : candidate)
}

export function appendScoringCandidate(candidates) {
  const rows = Array.isArray(candidates) ? candidates : []
  if (rows.length >= MAX_SCORING_CANDIDATES) return rows
  return [
    ...rows,
    createScoringCandidateInput({ completion_id: nextScoringCompletionId(rows) }),
  ]
}

export function removeScoringCandidate(candidates, index) {
  const rows = Array.isArray(candidates) ? candidates : []
  if (!Number.isInteger(index) || index < 0 || index >= rows.length) return rows
  if (rows.length <= MIN_SCORING_CANDIDATES) return rows
  return rows.filter((_, candidateIndex) => candidateIndex !== index)
}

export function buildScoringCandidates(candidates) {
  return (Array.isArray(candidates) ? candidates : []).map((candidate) => {
    const think = String(candidate?.think ?? '').trim()
    return {
      completion_id: normalizedCompletionId(candidate),
      answer: String(candidate?.answer ?? '').trim(),
      ...(think ? { think } : {}),
    }
  })
}
