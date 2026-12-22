export function nextCandidateCompletionId(candidates) {
  const rows = Array.isArray(candidates) ? candidates : []
  const usedIds = new Set(rows.map((candidate) => String(candidate?.completion_id ?? '').trim()))
  let sequence = rows.length + 1
  while (usedIds.has(`candidate-${sequence}`)) sequence += 1
  return `candidate-${sequence}`
}
