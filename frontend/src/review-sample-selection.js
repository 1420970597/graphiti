export function preserveReviewSampleSelection(samples, selectedSampleId) {
  if (samples.some((sample) => sample.sample_id === selectedSampleId)) return selectedSampleId
  return samples[0]?.sample_id ?? ''
}
