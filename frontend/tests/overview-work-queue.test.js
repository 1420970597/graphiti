import assert from 'node:assert/strict'
import test from 'node:test'
import {
  canIngestDocument,
  countPendingReviewSamples,
  countPendingReviewStatusCounts,
  documentDisplayStatus,
  isActionableIngestFailure,
  summarizeOverviewWork,
} from '../src/overview-work-queue.js'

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
    documentsFailedIngestion: 0,
    unresolvedPageCount: 2,
    activeJobCount: 4,
    pendingReviewCount: 3,
  })
})

test('distinguishes actionable ingest failure from ready, active, cancelled-history, and parse failures', () => {
  const summary = summarizeOverviewWork({
    documents: [
      { document_id: 'ready', parse_status: 'parsed', ingest_status: 'not_started' },
      { document_id: 'failed', parse_status: 'parsed', ingest_status: 'failed' },
      {
        document_id: 'failed-active',
        parse_status: 'parsed',
        ingest_status: 'failed',
      },
      {
        document_id: 'failed-cancelled-history',
        parse_status: 'parsed',
        ingest_status: 'failed',
      },
      {
        document_id: 'failed-unresolved',
        parse_status: 'parsed',
        ingest_status: 'failed',
        unresolved_pages: [2],
      },
      { document_id: 'parse-failed', parse_status: 'failed', ingest_status: 'failed' },
      { document_id: 'completed', parse_status: 'parsed', ingest_status: 'completed' },
    ],
    jobs: [
      {
        job_id: 'job-active-1',
        job_type: 'document_ingest',
        document_id: 'failed-active',
        status: 'queued',
      },
      {
        job_id: 'job-active-2',
        job_type: 'document_ingest',
        document_id: 'failed-active',
        status: 'running',
      },
      {
        job_id: 'job-cancelled',
        job_type: 'document_ingest',
        document_id: 'failed-cancelled-history',
        status: 'cancelled',
      },
    ],
  })

  assert.equal(summary.documentsReadyForIngestion, 1)
  assert.equal(summary.documentsFailedIngestion, 3)
  assert.equal(summary.activeJobCount, 2)
})

test('document status follows active job, document ingest precedence, then parse status', () => {
  const failed = { document_id: 'doc-failed', parse_status: 'parsed', ingest_status: 'failed' }
  assert.equal(documentDisplayStatus(failed, []), 'failed')
  assert.equal(documentDisplayStatus(failed, [
    { job_id: 'job-cancelled', job_type: 'document_ingest', document_id: 'doc-failed', status: 'cancelled' },
  ]), 'failed')
  assert.equal(documentDisplayStatus(failed, [
    { job_id: 'job-active', job_type: 'document_ingest', document_id: 'doc-failed', status: 'queued' },
  ]), 'queued')
  assert.equal(documentDisplayStatus({
    document_id: 'doc-running',
    parse_status: 'parsed',
    ingest_status: 'processing',
  }, []), 'processing')
  assert.equal(documentDisplayStatus({
    document_id: 'doc-completed',
    parse_status: 'parsed',
    ingest_status: 'completed',
  }, []), 'completed')
  assert.equal(documentDisplayStatus({
    document_id: 'doc-parse-failed',
    parse_status: 'failed',
    ingest_status: 'not_started',
  }, []), 'failed')
  assert.equal(documentDisplayStatus({
    document_id: 'doc-ready',
    parse_status: 'parsed',
    ingest_status: 'not_started',
  }, []), 'parsed')
})

test('actionable retry excludes active ingestions, completed documents, and unparsed documents', () => {
  const failed = { document_id: 'doc-failed', parse_status: 'parsed', ingest_status: 'failed' }
  const activeJob = {
    job_id: 'job-active',
    job_type: 'document_ingest',
    document_id: 'doc-failed',
    status: 'retry_wait',
  }
  assert.equal(isActionableIngestFailure(failed, []), true)
  assert.equal(canIngestDocument(failed, []), true)
  assert.equal(isActionableIngestFailure(failed, [activeJob]), false)
  assert.equal(canIngestDocument(failed, [activeJob]), false)
  assert.equal(isActionableIngestFailure({
    document_id: 'doc-ready',
    parse_status: 'parsed',
    ingest_status: 'not_started',
  }, []), false)
  assert.equal(canIngestDocument({
    document_id: 'doc-ready',
    parse_status: 'parsed',
    ingest_status: 'not_started',
  }, []), true)
  assert.equal(isActionableIngestFailure({
    document_id: 'doc-unparsed',
    parse_status: 'failed',
    ingest_status: 'failed',
  }, []), false)
  assert.equal(canIngestDocument({
    document_id: 'doc-unparsed',
    parse_status: 'failed',
    ingest_status: 'failed',
  }, []), false)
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

test('counts pending review from server status totals and ignores unknown or dirty values', () => {
  assert.equal(countPendingReviewStatusCounts({
    draft: 2,
    in_review: 1,
    needs_review: 4,
    approved: 9,
    rejected: 1,
    archived: 3,
    malformed: 'many',
    negative: -2,
  }), 7)
  assert.equal(countPendingReviewStatusCounts(null), 0)
  assert.equal(countPendingReviewStatusCounts({ approved: 5 }), 0)
})
