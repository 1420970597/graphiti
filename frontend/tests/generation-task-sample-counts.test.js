import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

function flowBody(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

test('task and overview views use grouped counts instead of per-task sample lists', () => {
  assert.doesNotMatch(mainSource, /samplesApi\.list\(\{ taskId/)

  const refresh = flowBody(
    'async function refreshGenerationTasks()',
    'async function openGenerationTaskDetails(',
  )
  assert.match(refresh, /samplesApi\.counts\(\)/)
  assert.match(refresh, /mergeTaskSampleCounts\(tasks, counts\?\.by_task\)/)
  assert.doesNotMatch(refresh, /samplesApi\.list/)

  const overview = flowBody(
    "if (page !== 'overview' || !tokenPresent)",
    "if (page !== 'generation' || !tokenPresent)",
  )
  assert.match(overview, /samplesApi\.counts\(\)/)
  assert.match(overview, /countPendingReviewStatusCounts\(counts\?\.by_status\)/)
  assert.doesNotMatch(overview, /samplesApi\.list/)
})

test('the task detail pages its samples and keeps the offset it is on', () => {
  const open = flowBody(
    'async function openGenerationTaskDetails(',
    'async function loadMoreGenerationTaskSamples(',
  )
  assert.match(open, /samplesApi\.page\(\{ taskId, limit: DEFAULT_PAGE_SIZE, offset: 0 \}\)/)
  assert.match(open, /nextOffset: typeof samplePageResult\?\.next_offset === 'number'/)

  const more = flowBody(
    'async function loadMoreGenerationTaskSamples(',
    'async function createGenerationTask(',
  )
  assert.match(more, /samplesApi\.page\(\{/)
  assert.match(more, /offset: nextOffset/)
  assert.match(more, /current\.taskId !== taskId \? current/)
})

test('large workspace lists expose bounded page controls and explicit truncation', () => {
  assert.match(mainSource, /还有更早的导出记录/)
  assert.match(mainSource, /加载更多样本/)
  assert.match(mainSource, /上一页/)
  assert.match(mainSource, /下一页/)
  assert.match(mainSource, /已加载 \$\{reviewSamples\.length\}/)
})
