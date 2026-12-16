const ACTIVE_STATUSES = new Set(['queued', 'running', 'retry_wait'])
const REVIEW_STATUSES = new Set(['draft', 'in_review', 'needs_review'])

export function summarizeOverviewWork({ documents = [], jobs = [], pendingReviewCount = 0 }) {
  const activeJobs = jobs.filter((job) => ACTIVE_STATUSES.has(job.status))
  const activeIngestions = new Set(
    activeJobs
      .filter((job) => job.job_type === 'document_ingest')
      .map((job) => job.document_id)
      .filter(Boolean),
  )
  const activePageEnrichments = new Map()
  const allPagesBeingEnriched = new Set()
  for (const job of activeJobs) {
    if (job.job_type !== 'page_enrichment' || !job.document_id) continue
    const pageNumbers = job.page_numbers ?? job.result?.page_numbers ?? []
    if (!pageNumbers.length) {
      allPagesBeingEnriched.add(job.document_id)
      continue
    }
    activePageEnrichments.set(
      job.document_id,
      new Set([...(activePageEnrichments.get(job.document_id) ?? []), ...pageNumbers]),
    )
  }

  return {
    documentsReadyForIngestion: documents.filter((document) => (
      document.parse_status === 'parsed'
      && document.ingest_status !== 'completed'
      && document.ingest_status !== 'processing'
      && !(document.unresolved_pages?.length)
      && !activeIngestions.has(document.document_id)
    )).length,
    unresolvedPageCount: documents.reduce(
      (count, document) => count + (document.unresolved_pages ?? []).filter(
        (pageNumber) => (
          !allPagesBeingEnriched.has(document.document_id)
          && !activePageEnrichments.get(document.document_id)?.has(pageNumber)
        ),
      ).length,
      0,
    ),
    activeJobCount: activeJobs.length,
    pendingReviewCount,
  }
}

export function countPendingReviewSamples(samples = []) {
  return samples.filter((sample) => REVIEW_STATUSES.has(sample.status)).length
}
