import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'

let vite
let buildDatasetExportRequest
let deriveExportFilterOptions
let filterApprovedExportSamples
let makeExportScenarioSnapshotKey
let selectCurrentExportPreview

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'export-filter-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    server: { middlewareMode: true, watch: null },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  const main = await vite.ssrLoadModule('/src/main.jsx')
  ;({
    buildDatasetExportRequest,
    deriveExportFilterOptions,
    filterApprovedExportSamples,
    makeExportScenarioSnapshotKey,
    selectCurrentExportPreview,
  } = main)
})

after(async () => {
  await vite?.close()
})

const samples = [
  {
    sample_id: 'sample-b', task_id: 'task-b', scenario_id: 'scenario-b',
    scenario_version: '2', status: 'approved', coverage_units: ['entity', 'shared'],
    evidence: [{ kind: 'episode', document_id: 'doc-b' }],
  },
  {
    sample_id: 'sample-a', task_id: 'task-a', scenario_id: 'scenario-a',
    scenario_version: '1', status: 'approved', coverage_units: ['shared'],
    evidence: [{ kind: 'episode', document_id: 'doc-a' }],
  },
  {
    sample_id: 'sample-draft', task_id: 'task-draft', scenario_id: 'scenario-draft',
    scenario_version: '4', status: 'draft', coverage_units: ['draft-only'],
    evidence: [{ kind: 'episode', document_id: 'doc-b' }],
  },
]

const documents = [
  { document_id: 'doc-a', corpus_id: 'corpus-a' },
  { document_id: 'doc-b', corpus_id: 'corpus-b' },
]

test('derives task, sample, scenario snapshot, and coverage options only from approved records', () => {
  assert.equal(typeof deriveExportFilterOptions, 'function')
  assert.deepEqual(deriveExportFilterOptions(samples, documents), {
    tasks: ['task-a', 'task-b'],
    sampleIds: ['sample-a', 'sample-b'],
    scenarioSnapshots: [
      { value: JSON.stringify(['scenario-a', '1']), label: 'scenario-a · v1' },
      { value: JSON.stringify(['scenario-b', '2']), label: 'scenario-b · v2' },
    ],
    coverageUnits: ['entity', 'shared'],
    corpusIds: ['corpus-a', 'corpus-b'],
  })
})

test('maps every export control to the server request without adding a status override', () => {
  const scenarioSnapshotKey = JSON.stringify(['scenario:compound', '7'])
  const request = buildDatasetExportRequest({
    format: 'alpaca',
    includeThink: false,
    taskId: 'task-a',
    sampleIds: ['sample-b', 'sample-a'],
    scenarioSnapshotKey,
    coverageUnits: ['shared'],
    corpusIds: ['corpus-a', 'corpus-b'],
  })

  assert.deepEqual(request, {
    format: 'alpaca',
    task_id: 'task-a',
    include_think: false,
    sample_ids: ['sample-b', 'sample-a'],
    scenario_id: 'scenario:compound',
    scenario_snapshot_version: 7,
    coverage_units: ['shared'],
    corpus_ids: ['corpus-a', 'corpus-b'],
  })
  assert.equal('status' in request, false)
  assert.equal(makeExportScenarioSnapshotKey('scenario:compound', '7'), scenarioSnapshotKey)
})

test('counts only approved samples that match all filters including evidence corpus', () => {
  const request = {
    format: 'alpaca',
    task_id: 'task-a',
    include_think: true,
    sample_ids: ['sample-a'],
    scenario_id: 'scenario-a',
    scenario_snapshot_version: 1,
    coverage_units: ['shared'],
    corpus_ids: ['corpus-a'],
  }

  assert.deepEqual(filterApprovedExportSamples(samples, request, documents), [samples[1]])
  assert.deepEqual(filterApprovedExportSamples(samples, {
    ...request,
    task_id: 'task-draft', sample_ids: ['sample-draft'], scenario_id: 'scenario-draft',
    scenario_snapshot_version: 4, coverage_units: ['draft-only'], corpus_ids: ['corpus-b'],
  }, documents), [])
})

test('selects a whole mixed-corpus sample when any evidence belongs to the selected corpus', () => {
  const mixedSample = {
    sample_id: 'sample-mixed', task_id: 'task-a', scenario_id: 'scenario-a',
    scenario_version: '1', status: 'approved', coverage_units: ['shared'],
    evidence: [
      { kind: 'episode', document_id: 'doc-a' },
      { kind: 'graph_edge', document_id: 'doc-b', source_id: 'edge-b' },
    ],
  }
  const request = buildDatasetExportRequest({
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds: ['corpus-b'],
  })
  const selected = filterApprovedExportSamples([mixedSample], request, documents)
  assert.deepEqual(selected, [mixedSample])
  assert.equal(selected[0].evidence.length, 2)
})

test('invalidates a completed preflight for every filter change', () => {
  const filters = {
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds: [],
  }
  const baseRequest = buildDatasetExportRequest(filters)
  const preview = { requestKey: JSON.stringify(baseRequest), eligible_sample_count: 1 }

  assert.equal(selectCurrentExportPreview(preview, baseRequest), preview)
  for (const change of [
    { format: 'grpo' },
    { includeThink: false },
    { taskId: 'task-a' },
    { sampleIds: ['sample-a'] },
    { scenarioSnapshotKey: JSON.stringify(['scenario-a', '1']) },
    { coverageUnits: ['shared'] },
    { corpusIds: ['corpus-a'] },
  ]) {
    const changedRequest = buildDatasetExportRequest({ ...filters, ...change })
    assert.notEqual(JSON.stringify(changedRequest), JSON.stringify(baseRequest))
    assert.equal(selectCurrentExportPreview(preview, changedRequest), null)
  }
})

test('passes LLaMA-Factory ZIP formats through with labels and no status override', () => {
  const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
  for (const [format, label] of [
    ['alpaca', 'Alpaca SFT（JSONL）'],
    ['sharegpt', 'ShareGPT SFT（JSONL）'],
    ['grpo', 'GRPO（Parquet）'],
    ['dpo', 'DPO（JSONL）'],
    ['llamafactory_sft', 'LLaMA-Factory SFT（ZIP）'],
    ['llamafactory_dpo', 'LLaMA-Factory DPO（ZIP）'],
  ]) {
    assert.ok(mainSource.includes(`value: '${format}', label: '${label}'`))
  }
  for (const format of ['llamafactory_sft', 'llamafactory_dpo']) {
    const request = buildDatasetExportRequest({
      format, includeThink: false, taskId: '', sampleIds: [],
      scenarioSnapshotKey: '', coverageUnits: [], corpusIds: [],
    })
    assert.equal(request.format, format)
    assert.equal(request.include_think, false)
    assert.equal('status' in request, false)
  }
  for (const hint of [
    'ZIP 包含 data.jsonl（每行一条 JSON 记录）与 dataset_info.json（官方列映射）；metadata_json 仅用于追溯，不映射到训练字段；只包含当前筛选的已批准样本。',
    'ZIP，包含 data.jsonl（每行一条 JSON 记录）和 dataset_info.json；映射 instruction/input/output 为 prompt/query/response，metadata_json 仅用于追溯，不映射到训练字段，think 遵循导出选项。',
    'ZIP，包含 data.jsonl（每行一条 JSON 记录）和 dataset_info.json；使用 ranking: true 与 prompt/chosen/rejected/system 列映射，metadata_json 仅用于追溯，不映射到训练字段。',
  ]) {
    assert.ok(mainSource.includes(hint))
  }
  assert.equal((mainSource.match(/metadata_json/g) ?? []).length, 3)
  assert.equal(mainSource.includes('data.json（标准 JSON 数组）'), false)
})

test('help manual pins current and legacy LLaMA-Factory package versions and files', () => {
  const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
  const helpStart = mainSource.indexOf('function renderHelp()')
  const helpEnd = mainSource.indexOf('const pageBody =', helpStart)
  assert.notEqual(helpStart, -1)
  assert.notEqual(helpEnd, -1)
  const help = mainSource.slice(helpStart, helpEnd)
  for (const fragment of [
    '当前版本 llamafactory.sft.zip.v2。',
    '当前版本 llamafactory.dpo.zip.v2。',
    '旧版 llamafactory.sft.zip.v1 与 llamafactory.dpo.zip.v1 使用 data.json（JSON 数组）和 dataset_info.json，仍可由项目读取器回读；metadata 含混合或嵌套结构时不保证兼容外部 LLaMA-Factory。',
  ]) {
    assert.ok(help.includes(fragment))
  }
  assert.equal(help.includes('data.json（标准 JSON 数组）'), false)
})

test('rejects malformed scenario snapshot controls instead of widening the export', () => {
  assert.throws(() => buildDatasetExportRequest({
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: 'not-json', coverageUnits: [], corpusIds: [],
  }), SyntaxError)
})
