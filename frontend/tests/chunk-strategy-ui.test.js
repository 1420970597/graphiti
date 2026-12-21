import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

test('registration form selects chunk strategy, defaults to line-first, and resets when reopened', () => {
  assert.match(mainSource, /useState\(DEFAULT_CHUNK_STRATEGY_VERSION\)/)
  assert.match(mainSource, /setDocumentChunkStrategy\(DEFAULT_CHUNK_STRATEGY_VERSION\)/)
  assert.match(mainSource, /name="chunking_strategy_version"/)
  assert.match(
    mainSource,
    /<DropdownField\s+label="分块策略"\s+name="chunking_strategy_version"\s+value=\{documentChunkStrategy\}\s+onValueChange=\{setDocumentChunkStrategy\}\s+options=\{CHUNK_STRATEGY_OPTIONS\}/s,
  )
})

test('document detail initializes saved or historical proposal and never coerces strategy version to number', () => {
  assert.match(
    mainSource,
    /chunking_strategy_version:\s*resolveInitialChunkStrategyVersion\(document\.chunking_strategy_version\)/,
  )
  assert.match(mainSource, /document\.chunking_strategy_version/)
  assert.match(
    mainSource,
    /<DropdownField\s+label="分块策略"\s+value=\{chunkProfile\.chunking_strategy_version\}\s+onValueChange=\{\(value\) => updateChunkProfile\('chunking_strategy_version', value\)\}/s,
  )
  assert.doesNotMatch(mainSource, /Object\.entries\(chunkProfile\)\.map/)
  assert.doesNotMatch(mainSource, /numericChunkProfile/)
  assert.match(mainSource, /切片策略 \{formatChunkStrategyLabel\(chunkView\.profile\)\}/)
})

test('chunk preview validates once through context and exposes one response error branch', () => {
  assert.match(mainSource, /createChunkPreviewContext\(/)
  assert.match(mainSource, /buildChunkProfileApplyPayload\(/)
  const previewStart = mainSource.indexOf('async function previewChunkProfile()')
  assert.notEqual(previewStart, -1)
  const previewEnd = mainSource.indexOf('async function applyChunkProfile()', previewStart)
  assert.notEqual(previewEnd, -1)
  const previewBody = mainSource.slice(previewStart, previewEnd)
  assert.match(previewBody, /createChunkPreviewContext\(\{/)
  assert.doesNotMatch(previewBody, /isValidChunkPreviewResponse/)
  assert.match(previewBody, /documentId:\s*document\.document_id/)
  assert.match(previewBody, /corpusId:\s*document\.corpus_id/)
  assert.match(previewBody, /groupId:\s*document\.group_id/)
  assert.equal(
    (previewBody.match(/分块预览响应与当前策略或参数不一致，请重新预览。/g) ?? []).length,
    1,
  )
  assert.doesNotMatch(mainSource, /isValidChunkPreviewResponse/)
  assert.match(mainSource, /!chunkApplyPayload/)
  assert.match(mainSource, /setChunkPreviewContext\(null\)/)
  assert.match(mainSource, /function refreshChunkDocument\(\)/)
  assert.match(mainSource, /onClick=\{refreshChunkDocument\}/)
  assert.match(
    mainSource,
    /setChunkProfileState\(preserveChunkProfileWrite\)/,
  )
  assert.match(mainSource, /const chunkProfileFieldsDisabled =/)
})

test('chunk strategy change and document refresh clear preview, pagination, filtering, and late requests', () => {
  const updateStart = mainSource.indexOf('function updateChunkProfile(')
  assert.notEqual(updateStart, -1)
  const updateBody = mainSource.slice(updateStart, updateStart + 500)
  assert.match(updateBody, /chunkPreviewRequest\.current \+= 1/)
  assert.match(updateBody, /setChunkPreview\(null\)/)
  assert.match(updateBody, /setChunkPreviewContext\(null\)/)
  assert.match(updateBody, /setChunkPage\(0\)/)
  assert.match(updateBody, /setChunkOnlyAnomalies\(false\)/)

  const refreshStart = mainSource.indexOf('function refreshChunkDocument()')
  assert.notEqual(refreshStart, -1)
  const refreshBody = mainSource.slice(refreshStart, refreshStart + 500)
  assert.match(refreshBody, /chunkPreviewRequest\.current \+= 1/)
  assert.match(refreshBody, /setChunkPreview\(null\)/)
  assert.match(refreshBody, /setChunkPreviewContext\(null\)/)
  assert.match(refreshBody, /onRefresh\(\)/)
})

test('help manual briefly distinguishes chunk priorities without accuracy claims', () => {
  assert.match(mainSource, /段落\s*→\s*换行\s*→\s*句末/)
  assert.match(mainSource, /段落\s*→\s*句末\s*→\s*换行/)
  const helpStart = mainSource.indexOf('function renderHelp()')
  assert.notEqual(helpStart, -1)
  const helpEnd = mainSource.indexOf('const pageBody = {', helpStart)
  const helpSection = mainSource.slice(helpStart, helpEnd)
  const strategyStart = helpSection.indexOf('分块策略')
  assert.notEqual(strategyStart, -1)
  const strategyEnd = helpSection.indexOf('</section>', strategyStart)
  const strategyHelp = helpSection.slice(strategyStart, strategyEnd)
  assert.match(strategyHelp, /换行优先/)
  assert.match(strategyHelp, /句末优先/)
  assert.doesNotMatch(strategyHelp, /原版/)
  assert.match(strategyHelp, /软换行/)
  assert.match(strategyHelp, /段落\s*→\s*换行\s*→\s*句末/)
  assert.match(strategyHelp, /段落\s*→\s*句末\s*→\s*换行/)
  assert.match(strategyHelp, /重新预览/)
  assert.doesNotMatch(strategyHelp, /准确|最佳|更准|推荐/)
})

test('chunk profile toolbar uses compact four-part layout with mobile wrapping', () => {
  assert.match(stylesSource, /\.chunk-profile-fields\s*\{[^}]*minmax\(220px, 1\.4fr\)/)
  assert.match(stylesSource, /\.chunk-profile-fields\s*\{[^}]*repeat\(3, minmax\(100px, 1fr\)\)/)
  const mobileStart = stylesSource.indexOf('@media (max-width: 760px)')
  assert.notEqual(mobileStart, -1)
  const mobileStyles = stylesSource.slice(mobileStart)
  assert.match(mobileStyles, /\.chunk-profile-strategy\s*\{[^}]*grid-column:\s*1 \/ -1/)
  assert.match(
    mobileStyles,
    /\.chunk-profile-fields\s*\{[^}]*grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\)/,
  )
})

function cssRuleBody(selector, source = stylesSource) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const match = source.match(new RegExp(`(?:^|\\n)\\s*${escaped}\\s*\\{([^}]*)\\}`))
  return match?.[1] ?? ''
}

test('document detail constrains grid tracks and chunk controls without hiding wide tables', () => {
  const constrainedRules = [
    ['.document-detail-content', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.document-detail-content', /min-width:\s*0/],
    ['.document-detail-tabs', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.document-detail-tab-content', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.document-detail-content > *', /min-width:\s*0/],
    ['.document-detail-tab-content > *', /min-width:\s*0/],
    ['.document-detail-toolbar', /min-width:\s*0/],
    ['.document-detail-meta', /min-width:\s*0/],
    ['.document-chunks-section', /min-width:\s*0/],
    ['.document-source-blocks', /min-width:\s*0/],
    ['.document-integrity-report', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.page-enrichment-toolbar', /min-width:\s*0/],
    ['.page-enrichment-toolbar', /flex-wrap:\s*wrap/],
    ['.page-batch-controls', /min-width:\s*0/],
    ['.page-batch-controls', /flex-wrap:\s*wrap/],
    ['.chunk-profile-toolbar', /min-width:\s*0/],
    ['.chunk-profile-toolbar', /flex-wrap:\s*wrap/],
    ['.chunk-profile-fields', /min-width:\s*0/],
    ['.chunk-profile-fields', /max-width:\s*min\(820px,\s*100%\)/],
    ['.chunk-profile-fields > *', /min-width:\s*0/],
    ['.chunk-profile-fields .openui-input', /width:\s*100%/],
    ['.chunk-profile-fields .openui-input', /min-width:\s*0/],
    ['.chunk-profile-fields .openui-select-trigger', /width:\s*100%/],
    ['.chunk-profile-fields .openui-select-trigger', /min-width:\s*0/],
    ['.chunk-profile-actions', /min-width:\s*0/],
    ['.chunk-profile-actions', /flex-wrap:\s*wrap/],
    ['.document-detail-content .table-wrap', /overflow-x:\s*auto/],
  ]
  for (const [selector, pattern] of constrainedRules) {
    const body = cssRuleBody(selector)
    assert.ok(body, `${selector} rule should exist`)
    assert.match(body, pattern, `${selector} should match ${pattern}`)
    assert.doesNotMatch(body, /overflow(-x)?:\s*(hidden|clip)/, `${selector} must not hide overflow`)
  }
  const mobileStart = stylesSource.indexOf('@media (max-width: 760px)')
  const mobileStyles = stylesSource.slice(mobileStart)
  assert.match(
    mobileStyles,
    /\.chunk-profile-fields\s*\{[^}]*grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\)/,
  )
  assert.match(stylesSource, /\.ops-table\s*\{[^}]*min-width:\s*700px/)
})
