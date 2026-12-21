import assert from 'node:assert/strict'
import test from 'node:test'
import { describeJobStageLabel, describeRecentJob } from '../src/recent-job-display.js'

const documents = [
  { document_id: 'doc-title', title: ' 海军作战指南 ', file_name: 'navy-guide.pdf' },
  { document_id: 'doc-file', title: '', file_name: 'fleet.pdf' },
]

test('recent document jobs show document titles, localized task type, and effective stage', () => {
  const display = describeRecentJob({
    job_id: 'job-1',
    document_id: 'doc-title',
    job_type: 'document_ingest',
    status: 'succeeded',
    stage: 'completed',
  }, documents)

  assert.equal(display.title, '海军作战指南')
  assert.equal(display.typeLabel, '文档入图')
  assert.equal(display.stageLabel, '已完成')
  assert.equal(display.subtitle, '文档入图 · 已完成')
  assert.match(display.idText, /doc-title/)
  assert.match(display.idText, /job-1/)
  assert.match(display.tooltip, /海军作战指南/)
  assert.doesNotMatch(`${display.title} ${display.subtitle}`, /completed|doc-title|job-1/)

  const fallback = describeRecentJob({
    job_id: 'job-2',
    document_id: 'doc-file',
    job_type: 'document_ingest',
    status: 'failed',
    stage: 'ingesting',
  }, documents)
  assert.equal(fallback.title, 'fleet.pdf')
  assert.equal(fallback.subtitle, '文档入图 · 写入图谱失败')
  assert.match(fallback.idText, /doc-file/)
})

test('recent page enrichment failures never expose raw job type tokens', () => {
  const display = describeRecentJob({
    job_id: 'job-3',
    document_id: 'doc-file',
    job_type: 'page_enrichment',
    status: 'failed',
    stage: 'page_enrichment',
  }, documents)

  assert.equal(display.title, 'fleet.pdf')
  assert.equal(display.stageLabel, '页面视觉识别失败')
  assert.equal(display.subtitle, '页面视觉识别失败')
  assert.doesNotMatch(`${display.title} ${display.subtitle}`, /page_enrichment/)
  assert.doesNotMatch(`${display.title} ${display.subtitle}`, /doc-file|job-3/)
  assert.match(display.idText, /doc-file/)
  assert.match(display.idText, /job-3/)
})

test('recent generation jobs fall back to task type and still expose task identifiers', () => {
  const display = describeRecentJob({
    job_id: 'job-4',
    task_id: 'task-4',
    job_type: 'dataset_generation',
    status: 'succeeded',
    stage: 'review',
  }, documents)

  assert.equal(display.title, '样本生成')
  assert.equal(display.subtitle, '待审核')
  assert.match(display.idText, /task-4/)
  assert.match(display.idText, /job-4/)
  assert.doesNotMatch(`${display.title} ${display.subtitle}`, /task-4|job-4|review/)

  const missingDocument = describeRecentJob({
    job_id: 'job-5',
    document_id: 'missing-document',
    job_type: 'document_ingest',
    status: 'running',
    stage: 'unknown_stage',
  }, documents)
  assert.equal(missingDocument.title, '文档入图')
  assert.equal(missingDocument.subtitle, '正在处理')
  assert.equal(describeJobStageLabel({ status: 'queued' }), '等待工作进程领取')
  assert.equal(describeJobStageLabel({ status: 'cancelled', stage: 'cancelled' }), '已取消')
})
