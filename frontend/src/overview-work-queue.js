import { isActiveJob } from './job-session-state.js'

const REVIEW_STATUSES = new Set(['draft', 'in_review', 'needs_review'])

function documentIngestJobs(documentId, jobs = []) {
  if (!documentId) return []
  return (Array.isArray(jobs) ? jobs : []).filter((job) => (
    job?.job_type === 'document_ingest' && job.document_id === documentId
  ))
}

export function activeIngestJobForDocument(documentId, jobs = []) {
  return documentIngestJobs(documentId, jobs).find(isActiveJob) ?? null
}

export function documentDisplayStatus(document = {}, jobs = []) {
  const activeJob = activeIngestJobForDocument(document?.document_id, jobs)
  if (activeJob) return activeJob.status
  if (document?.ingest_status === 'completed') return 'completed'
  if (document?.ingest_status === 'processing') return 'processing'
  if (document?.ingest_status === 'failed' || document?.parse_status === 'failed') {
    return 'failed'
  }
  return document?.parse_status
}

export function canIngestDocument(document = {}, jobs = []) {
  return document?.parse_status === 'parsed'
    && ['not_started', 'failed'].includes(document?.ingest_status)
    && !activeIngestJobForDocument(document?.document_id, jobs)
}

export function isActionableIngestFailure(document = {}, jobs = []) {
  return document?.parse_status === 'parsed'
    && document?.ingest_status === 'failed'
    && !activeIngestJobForDocument(document?.document_id, jobs)
}

function normalizeDocumentStats(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const stats = {}
  for (const key of [
    'total',
    'documents_ready_for_ingestion',
    'documents_failed_ingestion',
    'unresolved_page_count',
  ]) {
    if (!Number.isInteger(value[key]) || value[key] < 0) return null
    stats[key] = value[key]
  }
  return stats
}

export function summarizeOverviewWork({
  documents = [],
  jobs = [],
  pendingReviewCount = 0,
  documentStats = null,
}) {
  const documentList = Array.isArray(documents) ? documents : []
  const jobList = Array.isArray(jobs) ? jobs : []
  const serverDocumentStats = normalizeDocumentStats(documentStats)
  const activeJobs = jobList.filter(isActiveJob)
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
    documentsReadyForIngestion: serverDocumentStats
      ? serverDocumentStats.documents_ready_for_ingestion
      : documentList.filter((document) => (
        document?.parse_status === 'parsed'
        && !['completed', 'processing', 'failed'].includes(document?.ingest_status)
        && !(document?.unresolved_pages?.length)
        && !activeIngestions.has(document?.document_id)
      )).length,
    documentsFailedIngestion: serverDocumentStats
      ? serverDocumentStats.documents_failed_ingestion
      : documentList.filter((document) => (
        isActionableIngestFailure(document, jobList)
      )).length,
    unresolvedPageCount: serverDocumentStats
      ? serverDocumentStats.unresolved_page_count
      : documentList.reduce(
        (count, document) => count + (document?.unresolved_pages ?? []).filter(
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

// The server counts by status so the overview never downloads every sample.
export function countPendingReviewStatusCounts(byStatus = {}) {
  if (!byStatus || typeof byStatus !== 'object') return 0
  let total = 0
  for (const [status, count] of Object.entries(byStatus)) {
    if (!REVIEW_STATUSES.has(status) || !Number.isInteger(count) || count < 0) continue
    total += count
  }
  return total
}
