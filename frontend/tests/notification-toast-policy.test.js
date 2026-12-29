import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let DocumentExportPolicy
let DocumentListRow

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'notification-toast-policy-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ DocumentListRow } = await vite.ssrLoadModule('/src/main.jsx'))
  ;({ DocumentExportPolicy } = await vite.ssrLoadModule('/src/DocumentExportPolicy.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = workspaceSource
const exportPolicySource = readFileSync(new URL('../src/DocumentExportPolicy.jsx', import.meta.url), 'utf8')
const endpointCorrectionSource = readFileSync(new URL('../src/GraphEndpointCorrection.jsx', import.meta.url), 'utf8')

function sourceBetween(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim()
}

function renderDocumentRow(document, jobs = []) {
  return renderToStaticMarkup(React.createElement(
    'table',
    null,
    React.createElement(
      'tbody',
      null,
      React.createElement(DocumentListRow, {
        document,
        jobs,
        canWrite: true,
        submitting: false,
        onOpenDetails: () => {},
        onIngest: () => {},
        onCancelJob: () => {},
      }),
    ),
  ))
}

test('successful login restores session UI without a duplicate workspace-connected toast', () => {
  const loginBody = sourceBetween('async function login(event)', 'function openUserForm(')
  assert.match(loginBody, /result = await authApi\.login\(username, password, \{/)
  assert.match(loginBody, /resetPrivateWorkspaceState\(\)/)
  assert.match(loginBody, /setIdentity\(normalizeIdentity\(result\)\)/)
  assert.match(loginBody, /setTokenPresent\(true\)/)
  assert.match(loginBody, /setLoginOpen\(false\)/)
  assert.match(loginBody, /setLoginError\(''\)/)
  assert.match(loginBody, /if \(sessionEpoch\.current === epoch\) setLoginError\(formatLoginFailure\(error\)\)/)
  assert.doesNotMatch(loginBody, /setLoginError\(error\.message\)/)
  assert.doesNotMatch(loginBody, /notify\(|已连接业务工作区/)

  const modalStart = mainSource.indexOf('{loginOpen && <Modal title="登录"')
  const modalEnd = mainSource.indexOf('</Modal>', modalStart)
  assert.ok(modalStart >= 0 && modalEnd > modalStart)
  const loginModal = mainSource.slice(modalStart, modalEnd)
  assert.match(loginModal, /onClose=\{\(\) => \{ if \(tokenPresent\) setLoginOpen\(false\) \}\}/)
  assert.match(loginModal, /\{loginError && <Callout variant="danger" title="登录失败" description=\{loginError\} \/>\}/)
  assert.match(loginModal, /<Button variant="primary" type="submit" disabled=\{loginSaving\}>/)
})

test('in-page scenario completion relies on refreshed row status and keeps failure toasts', () => {
  const saveBody = sourceBetween('async function saveScenario(event)', 'async function publishScenario(')
  const saveDialogAt = saveBody.indexOf('setScenarioDialog(null)')
  const saveListAt = saveBody.indexOf("await loadScenarios({ query: '', offset: 0, errorPrefix: '场景列表刷新失败' })")
  assert.ok(saveDialogAt > 0 && saveDialogAt < saveListAt)
  assert.doesNotMatch(saveBody, /notify\(/)
  assert.doesNotMatch(saveBody.slice(saveListAt), /setScenarioError/)

  const publishBody = sourceBetween('async function publishScenario(', 'async function submitScenarioForReview(')
  assert.match(publishBody, /await scenariosApi\.publish\(templateId, version\)/)
  assert.match(publishBody, /await scenariosApi\.list\(scenarioSearch\.trim\(\), '', \{/)
  assert.match(publishBody, /setScenarios\(result\.items \?\? \[\]\)/)
  assert.doesNotMatch(publishBody, /已发布`\)/)
  assert.match(publishBody, /notify\('danger', formatUserFacingError\(error, \{ prefix: '发布失败' \}\)\)/)

  const submitBody = sourceBetween('async function submitScenarioForReview(', 'function openScenarioReview(')
  assert.match(submitBody, /await scenariosApi\.submitForReview\(templateId, version\)/)
  assert.match(submitBody, /await scenariosApi\.list\(scenarioSearch\.trim\(\), '', \{/)
  assert.doesNotMatch(submitBody, /已提交审核`\)/)
  assert.match(submitBody, /notify\('danger', formatUserFacingError\(error, \{ prefix: '提交审核失败' \}\)\)/)

  const reviewBody = sourceBetween('async function decideScenarioReview(approved)', 'async function loadScenarioDiff(')
  assert.match(reviewBody, /await scenariosApi\.review\(/)
  assert.match(reviewBody, /setScenarioReviewDialog\(null\)/)
  assert.match(reviewBody, /await reloadScenarios\(\)/)
  assert.match(reviewBody, /setScenarioReviewError\(formatUserFacingError\(error, \{ prefix: '场景审核提交失败' \}\)\)/)
  assert.doesNotMatch(reviewBody, /notify\(|场景审核通过|场景版本已退回/)

  const deactivateBody = sourceBetween('async function confirmDeactivateScenario()', 'async function openDocumentDialog()')
  assert.match(deactivateBody, /await scenariosApi\.deactivate\(target\.templateId, target\.version\)/)
  assert.match(deactivateBody, /setScenarioDeactivateTarget\(null\)/)
  assert.match(deactivateBody, /notify\('danger', formatUserFacingError\(error, \{ prefix: '停用失败' \}\)\)/)
  assert.doesNotMatch(deactivateBody, /notify\('success'|已停用`\)/)

  const scenariosView = sourceBetween('function renderScenarios()', 'function renderDocuments()')
  assert.match(scenariosView, /<StatusTag status=\{scenario\.status\} \/>/)
  assert.match(scenariosView, /审核意见：\{scenario\.review_note\}/)
})

test('in-page graph, scoring, review, export, policy, and user actions have visible status instead of success toasts', () => {
  const correctionSavedBody = sourceBetween('async function handleEndpointCorrectionSaved(', 'function applyExtractionProfileResponse(')
  assert.doesNotMatch(correctionSavedBody, /notify/)
  assert.match(correctionSavedBody, /clearGraphSearchState\(\)/)
  assert.match(correctionSavedBody, /await runGraphSearch\(\{ scope, query, filters, preserveRelationId \}\)/)
  assert.match(mainSource, /实体端点已修订，需重新复核/)
  assert.match(endpointCorrectionSource, /title="修订已保存" description=\{successMessage\}/)

  const profileBody = sourceBetween('async function createExtractionProfile(event)', 'useEffect(() => {')
  assert.doesNotMatch(profileBody, /notify/)
  assert.match(profileBody, /applyBoundExtractionProfile\(bound\)/)
  assert.match(mainSource, /当前版本 v\$\{extractionProfileMeta\.version\}/)
  assert.match(mainSource, /已固定到该图谱范围/)

  const graphReviewBody = sourceBetween('async function submitGraphReview(event)', 'async function reloadScenarios()')
  assert.doesNotMatch(graphReviewBody, /notify/)
  assert.match(graphReviewBody, /closeGraphReview\(\)/)
  assert.match(mainSource, /<StatusTag status=\{relation\.evidence_review\.status\} \/>/)
  assert.match(mainSource, /selectedGraphRelation\.evidence_review\.reviewer/)

  const scoreBody = sourceBetween('async function scoreSelectedSample(event)', 'async function submitSampleReview(status)')
  assert.doesNotMatch(scoreBody, /notify/)
  assert.match(scoreBody, /const sample = normalizeSample\(result\)/)
  assert.match(scoreBody, /setSelectedSample\(sample\)/)
  assert.match(scoreBody, /await reloadSamples\(\)/)
  assert.match(mainSource, /<h4>已保存评分<\/h4>/)

  const sampleReviewBody = sourceBetween('async function submitSampleReview(status)', 'function clearExportPreflight()')
  assert.doesNotMatch(sampleReviewBody, /notify/)
  assert.match(sampleReviewBody, /setSelectedSample\(sample\)/)
  assert.match(sampleReviewBody, /await reloadSamples\(\)/)
  assert.match(mainSource, /<StatusTag status=\{selectedSample\.status\} \/>/)

  const revokeBody = sourceBetween('async function revokeExportRecord(event)', 'async function login(event)')
  assert.doesNotMatch(revokeBody, /notify/)
  assert.match(revokeBody, /await reloadExportHistory\(\)/)
  assert.match(mainSource, /revoked \? '已撤销' : expired \? '已过期'/)

  const saveUserBody = sourceBetween('async function saveUser(event)', 'async function toggleUserActive(user)')
  assert.doesNotMatch(saveUserBody, /notify/)
  assert.match(saveUserBody, /setUserDialog\(null\)/)
  assert.match(saveUserBody, /reloadUsers\(\)/)

  const toggleUserBody = sourceBetween('async function toggleUserActive(user)', 'function invalidateSessionRequests()')
  assert.doesNotMatch(toggleUserBody, /notify/)
  assert.match(toggleUserBody, /reloadUsers\(\)/)
  assert.match(mainSource, /user\.is_active \? '启用' : '停用'/)

  const policyCallback = sourceBetween('onExportPolicySaved={() => {', '}}')
  assert.doesNotMatch(policyCallback, /notify\(|文档导出策略已更新/)
  assert.match(policyCallback, /setExportPreview\(null\)/)
  assert.match(policyCallback, /setExportPreviewState\(\{ loading: false, error: '' \}\)/)
  assert.match(exportPolicySource, /policy\.export_enabled \? '允许导出' : '禁止导出'/)
  assert.match(exportPolicySource, /saveState\.error && <Callout variant="danger" title="导出策略未保存"/)

  const policyMarkup = renderToStaticMarkup(React.createElement(DocumentExportPolicy, {
    document: { document_id: 'synthetic-doc', title: '合成文档' },
    initialPolicy: {
      document_id: 'synthetic-doc',
      export_enabled: false,
      reason: '合成撤权说明',
      updated_by: 'synthetic-admin',
      updated_at: '2026-12-22T10:00:00+00:00',
    },
    canManage: true,
  }))
  assert.match(policyMarkup, /禁止导出/)
  assert.match(policyMarkup, /合成撤权说明/)
})

test('document upload, page enrichment, ingest, and generation queue progress stay visibly conveyed without success toasts', () => {
  const uploadBody = sourceBetween('async function uploadDocument(event)', 'async function enrichPages(')
  assert.doesNotMatch(uploadBody, /notify/)
  assert.match(uploadBody, /setDocumentDialogOpen\(false\)/)
  assert.match(uploadBody, /setDocuments\(\(current\) => \[created, \.\.\.current\.filter\(\(item\) => item\.document_id !== created\.document_id\)\]\)/)
  assert.match(uploadBody, /catch \(error\) \{\s*if \(!isCurrentUpload\(\)\) return\s*if \(!isAbortError\(error\)\) setDocumentError\(formatUserFacingError\(error, \{ prefix: '文档登记失败' \}\)\)/)

  const uploadedMarkup = renderDocumentRow({
    document_id: 'synthetic-doc-new',
    title: '',
    file_name: 'synthetic-upload.txt',
    file_sha256: 'a'.repeat(64),
    corpus_id: 'corpus-a',
    group_id: 'graph-a',
    source_format: 'txt',
    source_block_count: 3,
    chunk_count: 7,
    parse_status: 'parsed',
    ingest_status: 'not_started',
  })
  const uploadedText = visibleText(uploadedMarkup)
  assert.match(uploadedText, /synthetic-upload\.txt/)
  assert.match(uploadedText, /待入图谱/)
  assert.match(uploadedMarkup, /<td[^>]*>7<\/td>/)

  const enrichBody = sourceBetween('async function enrichPages(', 'async function ingestDocument(')
  assert.doesNotMatch(enrichBody, /notify\('success'/)
  assert.ok(enrichBody.includes("notify('danger', formatUserFacingError(error, { prefix: '页面视觉识别任务提交失败' }))"))
  assert.match(enrichBody, /trackJob\(accepted, \{ page_numbers: batch \}, requestSeq\)/)
  assert.match(mainSource, /activeJobs\.map\(\(job\) => <div className="page-enrichment-job"/)
  assert.match(mainSource, /<strong>页面视觉识别任务<\/strong>/)

  const ingestBody = sourceBetween('async function ingestDocument(document)', 'async function refreshGenerationTasks(')
  assert.doesNotMatch(ingestBody, /notify\('success'|入图任务已排队|文档图谱入库任务已排队/)
  assert.ok(ingestBody.includes("notify('danger', '当前账号无文档图谱入库权限。')"))
  assert.ok(ingestBody.includes("notify('danger', formatIngestionSubmitFailure(error))"))
  assert.doesNotMatch(ingestBody, /notify\([^)]*图谱入库失败：\$\{error\.message\}/)
  assert.match(ingestBody, /trackJob\(accepted, \{ document_title: document\.title \|\| document\.file_name \}, requestSeq\)/)

  const queuedIngestMarkup = renderDocumentRow({
    document_id: 'synthetic-doc-queued',
    title: '合成排队文档',
    file_name: 'synthetic-queued.pdf',
    file_sha256: 'b'.repeat(64),
    corpus_id: 'corpus-a',
    group_id: 'graph-a',
    source_format: 'pdf',
    chunk_count: 4,
    parse_status: 'parsed',
    ingest_status: 'not_started',
  }, [{
    job_id: 'synthetic-ingest-job',
    job_type: 'document_ingest',
    document_id: 'synthetic-doc-queued',
    status: 'queued',
    progress: 0,
    stage: 'document_ingestion',
  }])
  const queuedIngestText = visibleText(queuedIngestMarkup)
  assert.match(queuedIngestText, /排队中/)
  assert.match(queuedIngestMarkup, /class="job-progress"/)
  assert.match(queuedIngestMarkup, /<progress max="100" value="0"/)

  const generateBody = sourceBetween('async function createGenerationTask(event)', 'async function reloadSamples()')
  assert.doesNotMatch(generateBody, /notify\(|生成任务已排队/)
  assert.match(generateBody, /trackJob\(accepted, \{ snapshot, graphScope \}, requestSeq\)/)
  assert.match(mainSource, /const activeGenerationJobs = jobs\.filter\(\(job\) => job\.job_type === 'dataset_generation' && isActiveJob\(job\)\)/)
  assert.match(mainSource, /<h2>生成任务正在处理<\/h2>/)
  assert.match(mainSource, /<JobProgress job=\{job\} onCancel=\{cancelJob\} canCancel=\{capabilities\.documentWrites\} \/>/)
})

test('background terminal completions and actionable permission or failure toasts are preserved', () => {
  const terminalBody = sourceBetween('function handleTerminalJob(job)', 'function trackJob(')
  for (const message of [
    '未生成样本：请查看覆盖报告和停止原因',
    '任务已生成 ${result.question_count} 条问题样本',
    '生成任务已完成，样本已写入服务端',
    '生成任务 ${job.task_id} 已取消',
    '文档内容已写入图谱',
    '文档图谱入库已取消',
    '视觉识别任务完成，本轮识别 ${processed} 页',
    "formatUserFacingError(job.error, { prefix: '页面视觉识别失败'",
    '页面视觉识别任务已取消',
  ]) {
    assert.ok(terminalBody.includes(message), `missing background completion message: ${message}`)
  }
  assert.ok(terminalBody.includes("if (job.status === 'failed') notify('danger', formatIngestionFailureToast(job))"))
  assert.doesNotMatch(terminalBody, /notify\([^)]*图谱入库失败：\$\{job\.error/)
  assert.match(terminalBody, /refreshGenerationTasks\(\)/)
  assert.match(terminalBody, /refreshDocumentsForCurrentView\(\)/)
  assert.match(terminalBody, /refreshDocumentDetails\(job\.document_id\)/)
  const refreshDocumentsBody = sourceBetween('function refreshDocumentsForCurrentView()', 'function reloadUsers()')
  assert.match(refreshDocumentsBody, /pageRef\.current === 'documents'[\s\S]*reloadDocuments\(\)/)
  assert.match(refreshDocumentsBody, /pageRef\.current === 'overview'[\s\S]*reloadOverviewDocuments\(\)/)
  assert.match(refreshDocumentsBody, /pageRef\.current === 'overview'[\s\S]*reloadDocumentStats\(\)/)
  assert.match(refreshDocumentsBody, /pageRef\.current === 'exports'[\s\S]*reloadExportOptions\(\)/)

  const cancelBody = sourceBetween('async function cancelJob(job)', 'async function refreshDocumentDetails(')
  assert.ok(cancelBody.includes("notify('danger', '当前账号无取消任务权限。')"))

  const outsideBackground = mainSource.replace(terminalBody, '')
  for (const line of outsideBackground.split('\n')) {
    if (!line.includes('notify(')) continue
    if (line.includes('function notify(')) continue
    assert.match(line, /notify\('danger',/, `unexpected non-error notification outside background jobs: ${line.trim()}`)
  }
})
