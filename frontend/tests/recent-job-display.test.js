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

test('succeeded generation jobs with failed zero-sample results show diagnostic fallback instead of completed success', () => {
  const job = {
    job_id: 'job-6',
    task_id: 'task-6',
    job_type: 'dataset_generation',
    status: 'succeeded',
    ok: true,
    progress: 35,
    stage: 'completed',
    result: {
      status: 'failed',
      sample_ids: [],
      stop_reason: 'no_verified_graph_evidence',
    },
  }
  const display = describeRecentJob(job, documents)

  assert.equal(display.title, '样本生成')
  assert.equal(display.stageLabel, '已返回诊断，未生成样本')
  assert.equal(display.subtitle, '已返回诊断，未生成样本')
  assert.equal(display.status, 'failed')
  assert.equal(display.statusLabel, '未生成样本')
  assert.equal(describeJobStageLabel(job), '已返回诊断，未生成样本')
  assert.match(display.tooltip, /未生成样本/)
  assert.doesNotMatch(`${display.subtitle} ${display.tooltip}`, /已完成/)
  assert.match(display.idText, /task-6/)
  assert.match(display.idText, /job-6/)
  assert.equal(job.status, 'succeeded')
  assert.equal(job.progress, 35)
  assert.equal(job.result.status, 'failed')

  const legacy = describeRecentJob({
    job_id: 'job-7',
    task_id: 'task-7',
    job_type: 'dataset_generation',
    status: 'succeeded',
    stage: 'review',
    result: {
      result: {
        status: 'failed',
        sample_ids: [],
        stop_reason: 'no_usable_questions',
      },
    },
  }, documents)
  assert.equal(legacy.stageLabel, '已返回诊断，未生成样本')
  assert.equal(legacy.subtitle, '已返回诊断，未生成样本')
  assert.equal(legacy.status, 'failed')
  assert.equal(legacy.statusLabel, '未生成样本')
  assert.match(legacy.tooltip, /未生成样本/)
})

test('diagnostic fallback stays scoped to successful dataset generation jobs with empty failed results', () => {
  const normalCases = [
    {
      job: {
        job_id: 'job-8',
        task_id: 'task-8',
        job_type: 'dataset_generation',
        status: 'succeeded',
        stage: 'review',
        result: { status: 'review', sample_ids: ['sample-a'] },
      },
      stageLabel: '待审核',
    },
    {
      job: {
        job_id: 'job-9',
        task_id: 'task-9',
        job_type: 'dataset_generation',
        status: 'succeeded',
        stage: 'completed',
        result: { status: 'failed', sample_ids: ['sample-a'] },
      },
      stageLabel: '已完成',
    },
    {
      job: {
        job_id: 'job-10',
        task_id: 'task-10',
        job_type: 'dataset_generation',
        status: 'succeeded',
        stage: 'completed',
        result: { status: 'failed' },
      },
      stageLabel: '已完成',
    },
    {
      job: {
        job_id: 'job-11',
        task_id: 'task-11',
        job_type: 'dataset_generation',
        status: 'succeeded',
        stage: 'completed',
        result: { status: 'failed', sample_ids: null },
      },
      stageLabel: '已完成',
    },
    {
      job: {
        job_id: 'job-12',
        document_id: 'doc-title',
        job_type: 'document_ingest',
        status: 'succeeded',
        stage: 'completed',
        result: { status: 'failed', sample_ids: [] },
      },
      stageLabel: '已完成',
    },
    {
      job: {
        job_id: 'job-13',
        task_id: 'task-13',
        job_type: 'dataset_generation',
        status: 'failed',
        stage: 'answer_generation',
        result: { status: 'failed', sample_ids: [] },
      },
      stageLabel: '生成答案失败',
    },
    {
      job: {
        job_id: 'job-14',
        task_id: 'task-14',
        job_type: 'dataset_generation',
        status: 'running',
        stage: 'answer_generation',
        result: { status: 'failed', sample_ids: [] },
      },
      stageLabel: '生成答案',
    },
  ]
  for (const { job, stageLabel } of normalCases) {
    const display = describeRecentJob(job, documents)
    assert.equal(display.stageLabel, stageLabel)
    assert.equal(display.status, job.status)
    assert.equal(display.statusLabel, '')
    assert.doesNotMatch(display.subtitle, /未生成样本/)
  }
})
