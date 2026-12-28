export function preserveReviewSampleSelection(samples, selectedSampleId) {
  const usable = Array.isArray(samples)
    ? samples.filter((sample) => typeof sample?.sample_id === 'string' && sample.sample_id)
    : []
  if (usable.some((sample) => sample.sample_id === selectedSampleId)) return selectedSampleId
  return usable[0]?.sample_id ?? ''
}
