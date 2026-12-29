import assert from 'node:assert/strict'
import test from 'node:test'

import {
  emptyExportOptions,
  exportOptionTruncationSummary,
  normalizeExportFilterOptions,
} from '../src/export-options.js'

test('normalizes bounded server export options and explicit truncation totals', () => {
  const options = normalizeExportFilterOptions({
    approved_total: 180,
    tasks: ['task-b', 'task-a'],
    tasks_total: 2,
    sample_ids: ['sample-b', 'sample-a'],
    sample_ids_total: 180,
    sample_ids_truncated: true,
    scenario_snapshots: [
      { scenario_id: 'scenario-b', scenario_version: '2' },
      { scenario_id: 'scenario-a', scenario_version: '1' },
      { scenario_id: 'scenario-b', scenario_version: '2' },
    ],
    scenario_snapshots_total: 3,
    coverage_units: ['entity', 'shared'],
    coverage_units_total: 2,
    corpus_ids: ['corpus-a', 'corpus-b'],
    corpus_ids_total: 3,
    graph_scopes: ['scope-a'],
    graph_scopes_total: 1,
    limit: 100,
    any_truncated: true,
  })

  assert.equal(options.loaded, true)
  assert.equal(options.approvedTotal, 180)
  assert.deepEqual(options.tasks, ['task-b', 'task-a'])
  assert.deepEqual(options.sampleIds, ['sample-b', 'sample-a'])
  assert.deepEqual(options.scenarioSnapshots, [
    { value: JSON.stringify(['scenario-a', '1']), label: 'scenario-a · v1' },
    { value: JSON.stringify(['scenario-b', '2']), label: 'scenario-b · v2' },
  ])
  assert.deepEqual(options.corpusIds, ['corpus-a', 'corpus-b'])
  assert.deepEqual(options.graphScopes, ['scope-a'])
  assert.equal(options.totals.sampleIds, 180)
  assert.equal(options.totals.corpusIds, 3)
  assert.equal(options.truncated.sampleIds, true)
  assert.equal(options.truncated.corpusIds, true)
  assert.equal(options.truncated.tasks, false)
  assert.equal(options.anyTruncated, true)
  assert.match(exportOptionTruncationSummary(options), /每类最多返回 100 项/)
  assert.match(exportOptionTruncationSummary(options), /样本 ID 2 \/ 共 180/)
  assert.match(exportOptionTruncationSummary(options), /语料库 2 \/ 共 3/)
})

test('malformed or partial option payloads fail closed without claiming full data', () => {
  assert.deepEqual(normalizeExportFilterOptions(null), emptyExportOptions())
  const options = normalizeExportFilterOptions({
    approved_total: -1,
    tasks: ['task-a', 5, null, '  '],
    tasks_total: 'many',
    scenario_snapshots: [{ scenario_id: 'scenario-1' }, null, { scenario_id: 's', scenario_version: 1 }],
  })
  assert.equal(options.loaded, true)
  assert.equal(options.approvedTotal, 0)
  assert.deepEqual(options.tasks, ['task-a'])
  assert.equal(options.totals.tasks, 1)
  assert.equal(options.anyTruncated, false)
  assert.deepEqual(options.scenarioSnapshots, [
    { value: JSON.stringify(['s', '1']), label: 's · v1' },
  ])
  assert.equal(exportOptionTruncationSummary(emptyExportOptions()), '')
})
