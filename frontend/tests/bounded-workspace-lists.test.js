import assert from 'node:assert/strict'
import test from 'node:test'
import { workspaceSource } from './helpers/app-source.js'

import { summarizeOverviewWork } from '../src/overview-work-queue.js'
import {
  DETAIL_INTEGRITY_PAGE_LIMIT,
  formatDetailPageNumbers,
} from '../src/detail-page-numbers.js'

const mainSource = workspaceSource

test('workspace lists request bounded server windows instead of full collections', () => {
  assert.doesNotMatch(mainSource, /samplesApi\.list\(/)
  assert.match(mainSource, /datasetsApi\.exportOptions\(\{\s*limit: EXPORT_OPTION_LIMIT/)
  assert.match(mainSource, /documentsApi\.list\('', \{\s*limit: OVERVIEW_DOCUMENT_WINDOW_SIZE/)
  assert.match(mainSource, /scenariosApi\.list\('', 'published', \{\s*limit: TEMPLATE_LIBRARY_LIMIT/)
  assert.match(mainSource, /generationTemplatesApi\.list\(\{ limit: TEMPLATE_LIBRARY_LIMIT \}/)
  assert.match(mainSource, /usersApi\.list\(\{ limit: USERS_PAGE_SIZE, offset/)
  assert.match(mainSource, /generationApi\.listTasks\(\{ limit: DEFAULT_PAGE_SIZE, offset/)
  assert.doesNotMatch(mainSource, /generationTemplatesApi\.list\(\{ limit: 500 \}/)
})

test('high-risk list pages expose total and truncation state', () => {
  for (const text of [
    '筛选选项已截断',
    '已发布场景版本已截断',
    '生成模板列表已截断',
    '文档统计暂不可用',
    '分页显示',
    '还有更早的任务',
  ]) {
    assert.ok(mainSource.includes(text), `missing explicit bounded-list state: ${text}`)
  }
})

test('overview uses server document stats without requiring the full document list', () => {
  assert.deepEqual(summarizeOverviewWork({
    documents: [{ document_id: 'recent-only', parse_status: 'parsed', ingest_status: 'not_started' }],
    jobs: [],
    pendingReviewCount: 2,
    documentStats: {
      total: 500,
      documents_ready_for_ingestion: 120,
      documents_failed_ingestion: 7,
      unresolved_page_count: 33,
    },
  }), {
    documentsReadyForIngestion: 120,
    documentsFailedIngestion: 7,
    unresolvedPageCount: 33,
    activeJobCount: 0,
    pendingReviewCount: 2,
  })
})

test('document integrity page lists render a bounded prefix with an explicit total', () => {
  assert.equal(formatDetailPageNumbers([]), '无')
  assert.equal(formatDetailPageNumbers([1, 2, 3]), '1、2、3')
  const pages = Array.from({ length: DETAIL_INTEGRITY_PAGE_LIMIT + 5 }, (_, index) => index + 1)
  const formatted = formatDetailPageNumbers(pages)
  assert.match(formatted, /… 等共 55 页$/)
  assert.equal(formatted.split('、').length, DETAIL_INTEGRITY_PAGE_LIMIT)
})
