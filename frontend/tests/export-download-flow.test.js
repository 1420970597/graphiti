import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'

const mainSource = workspaceSource

const filters = {
  format: 'alpaca',
  includeThink: false,
  taskId: 'task-synthetic',
  sampleIds: ['sample-synthetic-1'],
  scenarioSnapshotKey: JSON.stringify(['scenario-synthetic', '3']),
  coverageUnits: ['entity'],
  corpusIds: ['corpus-synthetic'],
  graphScopes: ['scope-synthetic'],
}

let vite
let buildDatasetExportRequest
let resolveDatasetExportAvailability
let selectCurrentExportPreview
let request

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    plugins: [{
      name: 'export-download-flow-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    buildDatasetExportRequest,
    resolveDatasetExportAvailability,
    selectCurrentExportPreview,
  } = await vite.ssrLoadModule('/src/main.jsx'))
  request = buildDatasetExportRequest(filters)
})

after(async () => {
  await vite?.close()
})

function preview(overrides = {}) {
  return {
    requestKey: JSON.stringify(request),
    format: 'alpaca',
    schema_version: 'alpaca-v1',
    matching_approved_sample_count: 2,
    eligible_sample_count: 2,
    invalid_sample_count: 0,
    sample_issues: [],
    sample_issues_truncated: false,
    warnings: [],
    ...overrides,
  }
}

test('blocks zero approved, zero passing, and invalid samples with safe guidance', () => {
  const newAvailability = resolveDatasetExportAvailability(preview({
    matching_approved_sample_count: 0,
    eligible_sample_count: 0,
    invalid_sample_count: 0,
  }))
  assert.equal(newAvailability.canDownload, false)
  assert.equal(newAvailability.title, '缺少已批准样本')
  assert.match(newAvailability.description, /没有已批准样本/)
  assert.match(newAvailability.description, /无法确认并下载/)

  const zeroPassing = resolveDatasetExportAvailability(preview({
    matching_approved_sample_count: 2,
    eligible_sample_count: 0,
    invalid_sample_count: 2,
    sample_issues: [{
      sample_id: 'sample-synthetic-secret',
      errors: ['synthetic private validation detail'],
      warnings: [],
    }],
  }))
  assert.equal(zeroPassing.canDownload, false)
  assert.equal(zeroPassing.title, '预检没有通过的样本')
  assert.match(zeroPassing.description, /没有通过预检的已批准样本/)
  assert.match(zeroPassing.description, /无法确认并下载/)
  assert.doesNotMatch(zeroPassing.description, /sample-synthetic-secret|synthetic private validation detail/)

  const invalid = resolveDatasetExportAvailability(preview({
    eligible_sample_count: 1,
    invalid_sample_count: 1,
  }))
  assert.equal(invalid.canDownload, false)
  assert.equal(invalid.title, '预检存在未通过样本')
  assert.match(invalid.description, /存在未通过预检的样本/)
  assert.match(invalid.description, /无法确认并下载/)
})

test('only enables download for integer eligible > 0 and integer invalid === 0', () => {
  const positive = preview()
  assert.equal(resolveDatasetExportAvailability(positive).canDownload, true)
  assert.equal(selectCurrentExportPreview(positive, request), positive)
  assert.equal(
    selectCurrentExportPreview(positive, buildDatasetExportRequest({ ...filters, graphScopes: ['scope-other'] })),
    null,
  )

  for (const overrides of [
    { eligible_sample_count: undefined },
    { eligible_sample_count: null },
    { eligible_sample_count: '2' },
    { eligible_sample_count: 1.5 },
    { eligible_sample_count: NaN },
    { eligible_sample_count: Infinity },
    { eligible_sample_count: -1 },
    { eligible_sample_count: 0 },
    { invalid_sample_count: undefined },
    { invalid_sample_count: null },
    { invalid_sample_count: '0' },
    { invalid_sample_count: 0.5 },
    { invalid_sample_count: NaN },
    { invalid_sample_count: Infinity },
    { invalid_sample_count: -1 },
    { invalid_sample_count: 1 },
  ]) {
    const availability = resolveDatasetExportAvailability(preview(overrides))
    assert.equal(availability.canDownload, false, JSON.stringify(overrides))
    assert.ok(availability.description, JSON.stringify(overrides))
  }

  const noPreview = resolveDatasetExportAvailability(null)
  assert.equal(noPreview.canDownload, false)
  assert.match(noPreview.description, /运行服务端预检/)
})

test('blocks truncated selections and only exact oversized artifact estimates', () => {
  const truncated = resolveDatasetExportAvailability(preview({
    selection_truncated: true,
    sample_limit: 2,
  }))
  assert.equal(truncated.canDownload, false)
  assert.match(truncated.title, /样本/)
  assert.match(truncated.description, /2/)

  const exactOversized = resolveDatasetExportAvailability(preview({
    artifact_estimate_exceeds_limit: true,
    artifact_estimate_kind: 'jsonl_exact',
    artifact_byte_limit: 1024,
  }))
  assert.equal(exactOversized.canDownload, false)
  assert.match(exactOversized.title, /产物/)
  assert.match(exactOversized.description, /1024/)

  const legacyOversized = resolveDatasetExportAvailability(preview({
    artifact_estimate_exceeds_limit: true,
    artifact_byte_limit: 1024,
  }))
  assert.equal(legacyOversized.canDownload, false)

  const approximateOversized = resolveDatasetExportAvailability(preview({
    artifact_estimate_exceeds_limit: true,
    artifact_estimate_kind: 'container_approximation',
    artifact_byte_limit: 1024,
  }))
  assert.equal(approximateOversized.canDownload, true)
  assert.equal(approximateOversized.title, '')

  const approximateButInvalid = resolveDatasetExportAvailability(preview({
    artifact_estimate_exceeds_limit: true,
    artifact_estimate_kind: 'container_approximation',
    invalid_sample_count: 1,
  }))
  assert.equal(approximateButInvalid.canDownload, false)
  assert.equal(approximateButInvalid.title, '预检存在未通过样本')
})

test('guards matching preview before confirm and checks session epoch before download', () => {
  const handlerStart = mainSource.indexOf('async function exportDataset(event)')
  const handlerEnd = mainSource.indexOf('async function previewDatasetExport()', handlerStart)
  assert.ok(handlerStart >= 0 && handlerEnd > handlerStart)
  const handler = mainSource.slice(handlerStart, handlerEnd)
  assert.doesNotMatch(handler, /performDatasetExport/)

  const missingPreviewAt = handler.indexOf('if (!currentPreview)')
  const availabilityAt = handler.indexOf('resolveDatasetExportAvailability(currentPreview)')
  const blockedAt = handler.indexOf('if (!availability.canDownload)')
  const confirmAt = handler.indexOf('if (!window.confirm(')
  const epochAt = handler.indexOf('const epoch = sessionEpoch.current')
  const exportAt = handler.indexOf('await datasetsApi.export(request,')
  const epochGuardAt = handler.indexOf('if (sessionEpoch.current !== epoch) return')
  const createUrlAt = handler.indexOf('URL.createObjectURL(result.blob)')
  const clickAt = handler.indexOf('anchor.click()')
  assert.ok(missingPreviewAt >= 0 && missingPreviewAt < availabilityAt)
  assert.ok(availabilityAt < blockedAt && blockedAt < confirmAt)
  assert.ok(confirmAt < epochAt && epochAt < exportAt)
  assert.ok(exportAt < epochGuardAt && epochGuardAt < createUrlAt && createUrlAt < clickAt)
  assert.doesNotMatch(handler.slice(epochGuardAt, createUrlAt), /\bawait\b/)
  assert.match(handler, /将请求导出 \$\{currentPreview\.eligible_sample_count\} 条已批准样本/)
  assert.match(handler, /服务端会再次校验审核状态、来源证据和 schema。继续下载？/)
})

test('renders visible warning and disables submit using the shared availability decision', () => {
  const exportsStart = mainSource.indexOf('function renderExports()')
  const exportsEnd = mainSource.indexOf('function renderSettings()', exportsStart)
  assert.ok(exportsStart >= 0 && exportsEnd > exportsStart)
  const exportsView = mainSource.slice(exportsStart, exportsEnd)
  assert.match(exportsView, /const currentExportAvailability = resolveDatasetExportAvailability\(currentExportPreview\)/)
  assert.match(exportsView, /currentExportPreview && !currentExportAvailability\.canDownload && <Callout variant="warning" title=\{currentExportAvailability\.title\} description=\{currentExportAvailability\.description\} \/>/)
  assert.match(exportsView, /type="submit" disabled=\{exportState\.loading \|\| exportPreviewState\.loading \|\| exportOptionsState\.loading \|\| !currentExportAvailability\.canDownload\}/)
  assert.doesNotMatch(exportsView, /DatasetExportSubmissionControls|performDatasetExport/)
})
