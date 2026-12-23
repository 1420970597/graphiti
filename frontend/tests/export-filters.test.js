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

test('adds an instruction override only for Alpaca-family formats and non-empty text', () => {
  const base = {
    includeThink: true, taskId: '', sampleIds: [], scenarioSnapshotKey: '',
    coverageUnits: [], corpusIds: [],
  }
  assert.equal(
    buildDatasetExportRequest({ ...base, format: 'alpaca', instruction: '  统一指令。  ' }).instruction,
    '统一指令。',
  )
  assert.equal(
    buildDatasetExportRequest({ ...base, format: 'llamafactory_sft', instruction: 'x' }).instruction,
    'x',
  )
  for (const format of ['sharegpt', 'grpo', 'dpo', 'llamafactory_dpo']) {
    assert.equal(
      'instruction' in buildDatasetExportRequest({ ...base, format, instruction: 'x' }),
      false,
      format,
    )
  }
  assert.equal(
    'instruction' in buildDatasetExportRequest({ ...base, format: 'alpaca', instruction: '   ' }),
    false,
  )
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

test('selects a mixed-corpus sample only when every source corpus is selected', () => {
  const mixedSample = {
    sample_id: 'sample-mixed', task_id: 'task-a', scenario_id: 'scenario-a',
    scenario_version: '1', status: 'approved', coverage_units: ['shared'],
    evidence: [
      { kind: 'episode', document_id: 'doc-a' },
      { kind: 'graph_edge', document_id: 'doc-b', source_id: 'edge-b' },
    ],
  }
  const request = (corpusIds) => buildDatasetExportRequest({
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds,
  })
  assert.deepEqual(filterApprovedExportSamples([mixedSample], request(['corpus-a']), documents), [])
  assert.deepEqual(filterApprovedExportSamples([mixedSample], request(['corpus-b']), documents), [])
  const selected = filterApprovedExportSamples([mixedSample], request(['corpus-a', 'corpus-b']), documents)
  assert.deepEqual(selected, [mixedSample])
  assert.equal(selected[0].evidence.length, 2)
})

test('corpus scope includes pinned correction dependencies and fails closed on malformed pins', () => {
  const scopedDocuments = [
    { document_id: 'doc-a', corpus_id: 'corpus-a' },
    { document_id: 'doc-b', corpus_id: 'corpus-b' },
    { document_id: 'doc-c', corpus_id: 'corpus-c' },
  ]
  const request = (corpusIds) => buildDatasetExportRequest({
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds,
  })
  const sample = (metadata, evidence = [{ kind: 'episode', document_id: 'doc-a' }]) => ({
    sample_id: 'sample-pinned', task_id: 'task-a', scenario_id: 'scenario-a',
    scenario_version: '1', status: 'approved', coverage_units: [], evidence, metadata,
  })
  const pinned = sample({ correction_document_ids: ['doc-c'] })
  assert.deepEqual(filterApprovedExportSamples([pinned], request(['corpus-a']), scopedDocuments), [])
  assert.deepEqual(filterApprovedExportSamples([pinned], request(['corpus-c']), scopedDocuments), [])
  assert.deepEqual(
    filterApprovedExportSamples([pinned], request(['corpus-a', 'corpus-c']), scopedDocuments),
    [pinned],
  )
  const emptyPins = sample({ correction_document_ids: [] })
  assert.deepEqual(filterApprovedExportSamples([emptyPins], request(['corpus-a']), scopedDocuments), [emptyPins])
  for (const metadata of [
    { correction_document_ids: 'doc-c' },
    { correction_document_ids: [' doc-c'] },
    { correction_document_ids: ['doc c'] },
    { correction_document_ids: ['doc-c', 'doc-c'] },
    { correction_document_ids: [''] },
    { correction_document_ids: [1] },
    { correction_document_ids: ['doc-missing'] },
  ]) {
    assert.deepEqual(
      filterApprovedExportSamples([sample(metadata)], request(['corpus-a', 'corpus-c']), scopedDocuments),
      [],
      JSON.stringify(metadata),
    )
  }
})

test('scenario-field evidence is skipped while unresolved sources fail closed', () => {
  const request = (corpusIds) => buildDatasetExportRequest({
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds,
  })
  const scenarioOnly = {
    sample_id: 'sample-scenario', task_id: 'task-a', scenario_id: 'scenario-a',
    scenario_version: '1', status: 'approved', coverage_units: [],
    evidence: [{ kind: 'scenario_field', field_path: 'situation' }],
  }
  const scenarioWithDocument = {
    ...scenarioOnly,
    sample_id: 'sample-scenario-document',
    evidence: [
      { kind: 'scenario_field', field_path: 'situation' },
      { kind: 'episode', document_id: 'doc-a' },
    ],
  }
  const unknownEvidence = {
    ...scenarioOnly,
    sample_id: 'sample-unknown',
    evidence: [{ kind: 'episode', document_id: 'doc-missing' }],
  }
  const missingDocumentId = {
    ...scenarioOnly,
    sample_id: 'sample-missing-id',
    evidence: [{ kind: 'episode' }],
  }
  assert.deepEqual(
    filterApprovedExportSamples([scenarioOnly, scenarioWithDocument, unknownEvidence, missingDocumentId], request(['corpus-a']), documents),
    [scenarioWithDocument],
  )
  // Without a corpus filter the local estimate stays unrestricted, matching
  // the server's early return for an empty corpus scope.
  assert.deepEqual(
    filterApprovedExportSamples([scenarioOnly, unknownEvidence, missingDocumentId], request([]), documents),
    [scenarioOnly, unknownEvidence, missingDocumentId],
  )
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

test('passes LLaMA-Factory ZIP formats through without a status override', () => {
  for (const format of ['llamafactory_sft', 'llamafactory_dpo']) {
    const request = buildDatasetExportRequest({
      format, includeThink: false, taskId: '', sampleIds: [],
      scenarioSnapshotKey: '', coverageUnits: [], corpusIds: [],
    })
    assert.equal(request.format, format)
    assert.equal(request.include_think, false)
    assert.equal('status' in request, false)
  }
})

test('requests the trainer-only projection only on explicit opt-in for LLaMA-Factory formats', () => {
  const base = {
    includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds: [],
  }
  for (const format of ['llamafactory_sft', 'llamafactory_dpo']) {
    assert.equal('trainer_only' in buildDatasetExportRequest({ ...base, format }), false)
    assert.equal(
      'trainer_only' in buildDatasetExportRequest({ ...base, format, trainerOnly: false }),
      false,
    )
    assert.equal(
      buildDatasetExportRequest({ ...base, format, trainerOnly: true }).trainer_only,
      true,
    )
  }
  for (const format of ['alpaca', 'sharegpt', 'grpo', 'dpo']) {
    assert.equal(
      'trainer_only' in buildDatasetExportRequest({ ...base, format, trainerOnly: true }),
      false,
      format,
    )
  }
  const canonical = buildDatasetExportRequest({ ...base, format: 'llamafactory_sft' })
  const preview = { requestKey: JSON.stringify(canonical), eligible_sample_count: 1 }
  assert.equal(selectCurrentExportPreview(preview, canonical), preview)
  assert.equal(
    selectCurrentExportPreview(
      preview,
      buildDatasetExportRequest({ ...base, format: 'llamafactory_sft', trainerOnly: true }),
    ),
    null,
  )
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
    '在官方默认 SFT 模板中作为 user 轮内容，SFT 记录没有 system 列',
    '与 SFT 不同，样本 instruction 进入 system 列',
    'LLaMA-Factory 仅训练列副本',
    '服务端始终生成、校验并保留含 metadata_json 的规范包',
    '旧版 llamafactory.sft.zip.v1 与 llamafactory.dpo.zip.v1 使用 data.json（JSON 数组）和 dataset_info.json，仍可由项目读取器回读；metadata 含混合或嵌套结构时不保证兼容外部 LLaMA-Factory。',
  ]) {
    assert.ok(help.includes(fragment), fragment)
  }
  assert.equal(help.includes('data.json（标准 JSON 数组）'), false)
})

test('rejects malformed scenario snapshot controls instead of widening the export', () => {
  assert.throws(() => buildDatasetExportRequest({
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: 'not-json', coverageUnits: [], corpusIds: [],
  }), SyntaxError)
})
