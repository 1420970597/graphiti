import assert from 'node:assert/strict'
import test from 'node:test'
import { countPendingReviewSamples, summarizeOverviewWork } from '../src/overview-work-queue.js'

test('summarizes actionable document and background work without counting active ingestions twice', () => {
  assert.deepEqual(summarizeOverviewWork({
    documents: [
      { document_id: 'ready', parse_status: 'parsed', ingest_status: 'not_started' },
      { document_id: 'active', parse_status: 'parsed', ingest_status: 'processing' },
      { document_id: 'done', parse_status: 'parsed', ingest_status: 'completed' },
      { document_id: 'failed-parse', parse_status: 'failed', ingest_status: 'not_started', unresolved_pages: [1] },
      { document_id: 'stale-processing', parse_status: 'parsed', ingest_status: 'processing' },
      { document_id: 'pages', parse_status: 'parsed', ingest_status: 'not_started', unresolved_pages: [2, 4] },
      { document_id: 'all-pages', parse_status: 'parsed', ingest_status: 'not_started', unresolved_pages: [1, 3] },
    ],
    jobs: [
      { job_type: 'document_ingest', document_id: 'active', status: 'running' },
      { job_type: 'dataset_generation', task_id: 'task-1', status: 'queued' },
      { job_type: 'page_enrichment', document_id: 'pages', page_numbers: [2], status: 'running' },
      { job_type: 'page_enrichment', document_id: 'all-pages', page_numbers: [], status: 'running' },
      { job_type: 'document_ingest', document_id: 'done', status: 'succeeded' },
    ],
    pendingReviewCount: 3,
  }), {
    documentsReadyForIngestion: 1,
    unresolvedPageCount: 2,
    activeJobCount: 4,
    pendingReviewCount: 3,
  })
})

test('counts only samples awaiting human review', () => {
  assert.equal(countPendingReviewSamples([
    { status: 'draft' },
    { status: 'needs_review' },
    { status: 'in_review' },
    { status: 'approved' },
    { status: 'rejected' },
  ]), 3)
})
