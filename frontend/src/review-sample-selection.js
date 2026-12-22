export function preserveReviewSampleSelection(samples, selectedSampleId) {
  const usable = Array.isArray(samples)
    ? samples.filter((sample) => typeof sample?.sample_id === 'string' && sample.sample_id)
    : []
  if (usable.some((sample) => sample.sample_id === selectedSampleId)) return selectedSampleId
  return usable[0]?.sample_id ?? ''
}

export function filterReviewSamples(samples, query) {
  const normalizedQuery = String(query ?? '').trim().toLocaleLowerCase()
  if (!normalizedQuery) return samples

  return samples.filter((sample) => (
    [sample.question, sample.sample_id, sample.task_id, sample.scenario_id]
      .some((value) => String(value ?? '').toLocaleLowerCase().includes(normalizedQuery))
  ))
}
