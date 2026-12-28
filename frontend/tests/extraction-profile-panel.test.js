import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  bindExtractionProfileResponse,
  getExtractionProfileError,
  getExtractionProfileSave,
  resolveExtractionProfileView,
  withExtractionProfileError,
} from '../src/graph-extraction-profile.js'

let vite
let ExtractionProfilePanel

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'extraction-profile-panel-test-entrypoint',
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
  ;({ ExtractionProfilePanel } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const fullHash = '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
const shortHash = '0123456789ab…'
const mainSource = workspaceSource
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

const profile = {
  schema_version: 1,
  entities: [
    { name: 'Facility', description: 'A synthetic site.', properties: [], identity_properties: [] },
    { name: 'Unit', description: 'A synthetic team.', properties: [], identity_properties: [] },
  ],
  edges: [{ name: 'LOCATED_IN', description: 'Synthetic location link.', properties: [] }],
  edge_type_map: [{ source_type: 'Unit', target_type: 'Facility', edge_types: ['LOCATED_IN'] }],
  custom_extraction_instructions: 'Extract only stated facts.',
}

const draft = {
  schemaVersion: '1',
  entities: JSON.stringify(profile.entities, null, 2),
  edges: JSON.stringify(profile.edges, null, 2),
  edgeTypeMap: JSON.stringify(profile.edge_type_map, null, 2),
  instructions: profile.custom_extraction_instructions,
}

function renderPanel(props = {}) {
  return renderToStaticMarkup(React.createElement(ExtractionProfilePanel, {
    graphScope: 'scope-synthetic',
    onGraphScopeChange: () => {},
    extractionProfileDraft: draft,
    onExtractionProfileDraftChange: () => {},
    extractionProfileMeta: {
      profile,
      version: 7,
      sha256: fullHash,
      pinned: false,
      locked: false,
      history: [],
    },
    extractionProfileState: { loading: false, error: '' },
    extractionProfileSaving: false,
    extractionProfileError: '',
    canManageGraphProfile: true,
    graphProfileLocked: false,
    onReload: () => {},
    onSubmit: () => {},
    ...props,
  }))
}

function detailsMarkup(markup) {
  const match = markup.match(
    /<details class="advanced-fields extraction-profile-advanced">([\s\S]*?)<\/details>/,
  )
  assert.ok(match, 'extraction profile advanced details should render')
  return { tag: match[0].slice(0, match[0].indexOf('>') + 1), body: match[1] }
}

test('defaults to a readable summary and a collapsed accessible advanced editor', () => {
  const markup = renderPanel()
  const details = detailsMarkup(markup)

  assert.doesNotMatch(details.tag, /\bopen\b/)
  assert.match(markup, /当前配置摘要/)
  assert.match(markup, /仅影响当前图谱范围/)
  assert.match(markup, /当前已保存版本包含 2 个实体类型、1 个关系类型、1 条端点映射，并设置了自定义抽取指令。/)
  assert.match(markup, /抽取配置决定该图谱范围写入图谱时如何抽取实体与关系/)
  assert.match(markup, /适合在首次写入图谱前调整/)
  assert.match(markup, /范围锁定或已有图谱数据后不可更换配置/)
  assert.match(markup, /当前版本 v7/)
  assert.match(markup, /未固定/)
  assert.match(markup, /未锁定/)

  assert.match(details.body, /<summary>高级 JSON 数组与抽取指令编辑<\/summary>/)
  assert.match(details.body, /实体类型 JSON 数组/)
  assert.match(details.body, /关系类型 JSON 数组/)
  assert.match(details.body, /端点关系映射 JSON 数组/)
  assert.match(details.body, /抽取指令/)
  assert.match(details.body, /配置结构版本/)
  assert.match(details.body, /最多 64 个；名称最多 64 字符/)
  assert.match(details.body, /最多 256 条/)
  // Native maxlength counts UTF-16 units, so it is twice the 8000-code-point
  // server bound; the visible hint keeps the real limit.
  assert.match(details.body, /maxlength="16000"/i)
  assert.match(details.body, /最多 8000 字符，当前 \d+ 字符/)
  const textareas = details.body.match(/<textarea\b[^>]*>/g) ?? []
  assert.equal(textareas.length, 4)
  for (const textarea of textareas) assert.doesNotMatch(textarea, /\breadonly=""/i)
  assert.match(markup, /创建新版本/)
  assert.match(markup, /type="submit"/)
})

test('shows only a shortened hash, copies the full hash, and exposes an accessible button', () => {
  const markup = renderPanel()
  assert.match(markup, new RegExp(`SHA-256 <code>${shortHash}</code>`))
  assert.equal(markup.includes(fullHash), false)
  assert.equal((markup.match(new RegExp(shortHash, 'g')) ?? []).length, 1)

  const copyButton = markup.match(
    /<button\b[^>]*aria-label="复制完整 SHA-256 哈希"[^>]*>[\s\S]*?<\/button>/,
  )?.[0] ?? ''
  assert.ok(copyButton, 'copy hash button should render')
  assert.match(copyButton, /\btype="button"/)
  assert.match(copyButton, /\btitle="复制完整 SHA-256 哈希"/)
  assert.match(copyButton, /复制完整哈希/)
  assert.doesNotMatch(copyButton, /\bdisabled=""/)

  const panelSourceStart = mainSource.indexOf('export function ExtractionProfilePanel(')
  const panelSourceEnd = mainSource.indexOf('export function DocumentRegistrationScopeFields(', panelSourceStart)
  assert.ok(panelSourceStart >= 0 && panelSourceEnd > panelSourceStart)
  const panelSource = mainSource.slice(panelSourceStart, panelSourceEnd)
  assert.match(panelSource, /await copyExtractionProfileHash\(fullHash\)/)
  assert.match(panelSource, /已复制完整 SHA-256 哈希/)
  assert.match(panelSource, /复制失败，请确认浏览器允许访问剪贴板后重试/)
  assert.match(panelSource, /role=\{copyFeedback\.status === 'error' \? 'alert' : 'status'\}/)
  assert.match(stylesSource, /\.extraction-profile-advanced > summary:focus-visible\s*\{[^}]*outline:/s)
})

test('summarizes an unconfigured scope without exposing saved version or hash controls', () => {
  const markup = renderPanel({
    extractionProfileDraft: {
      schemaVersion: '1',
      entities: '',
      edges: '',
      edgeTypeMap: '',
      instructions: '',
    },
    extractionProfileMeta: {
      profile: null,
      version: null,
      sha256: null,
      pinned: false,
      locked: false,
      history: [],
    },
  })
  assert.match(markup, /尚无已保存版本/)
  assert.match(markup, /尚无已保存的自定义配置，首次写入图谱时使用默认抽取规则。/)
  assert.doesNotMatch(markup, /复制完整 SHA-256 哈希/)
  assert.doesNotMatch(markup, /SHA-256/)
})

test('keeps read-only accounts on the summary with read-only advanced fields and no save control', () => {
  const markup = renderPanel({ canManageGraphProfile: false })
  const details = detailsMarkup(markup)
  const textareas = details.body.match(/<textarea\b[^>]*>/g) ?? []
  assert.equal(textareas.length, 4)
  for (const textarea of textareas) assert.match(textarea, /\breadonly=""/i)
  assert.match(markup, /当前账号仅可查看抽取配置。/)
  assert.doesNotMatch(markup, /创建新版本/)
  assert.doesNotMatch(markup, /type="submit"/)
  assert.match(markup, /复制完整 SHA-256 哈希/)
})

test('keeps pinned and locked scopes immutable even for administrators', () => {
  const markup = renderPanel({
    graphProfileLocked: true,
    extractionProfileMeta: {
      profile,
      version: 7,
      sha256: fullHash,
      pinned: true,
      locked: true,
      history: [],
    },
  })
  const details = detailsMarkup(markup)
  for (const textarea of details.body.match(/<textarea\b[^>]*>/g) ?? []) {
    assert.match(textarea, /\breadonly=""/i)
  }
  assert.match(markup, /已固定到该图谱范围/)
  assert.match(markup, /已锁定，不可修改/)
  assert.match(markup, /图谱范围已锁定/)
  assert.match(markup, /该范围中的配置已固定，不可修改。/)
  assert.doesNotMatch(markup, /创建新版本/)
  assert.doesNotMatch(markup, /type="submit"/)
})

test('keeps profile errors, loading state, and saving state visible and accessible', () => {
  const markup = renderPanel({
    extractionProfileState: { loading: true, error: '读取合成配置失败。' },
    extractionProfileError: '实体类型必须是有效 JSON。',
    extractionProfileSaving: true,
  })
  assert.match(markup, /正在读取抽取配置…/)
  assert.match(markup, /openui-callout-title">配置读取失败</)
  assert.match(markup, /读取合成配置失败。/)
  assert.match(markup, /openui-callout-title">配置未保存</)
  assert.match(markup, /实体类型必须是有效 JSON。/)
  const submitButton = markup.match(/<button\b[^>]*type="submit"[^>]*>[\s\S]*?<\/button>/)?.[0] ?? ''
  assert.ok(submitButton)
  assert.match(submitButton, /\bdisabled=""/)
  assert.match(submitButton, /正在创建…/)
})

test('drives editable fields and the submit button from the shared can-submit decision', () => {
  const blocked = renderPanel({ extractionProfileCanSubmit: false })
  const blockedDetails = detailsMarkup(blocked)
  const blockedTextareas = blockedDetails.body.match(/<textarea\b[^>]*>/g) ?? []
  assert.equal(blockedTextareas.length, 4)
  for (const textarea of blockedTextareas) assert.match(textarea, /\breadonly=""/i)
  const blockedButton = blocked.match(/<button\b[^>]*type="submit"[^>]*>[\s\S]*?<\/button>/)?.[0] ?? ''
  assert.ok(blockedButton)
  assert.match(blockedButton, /\bdisabled=""/)

  const allowed = renderPanel({ extractionProfileCanSubmit: true })
  const allowedDetails = detailsMarkup(allowed)
  const allowedTextareas = allowedDetails.body.match(/<textarea\b[^>]*>/g) ?? []
  assert.equal(allowedTextareas.length, 4)
  for (const textarea of allowedTextareas) assert.doesNotMatch(textarea, /\breadonly=""/i)
  const allowedButton = allowed.match(/<button\b[^>]*type="submit"[^>]*>[\s\S]*?<\/button>/)?.[0] ?? ''
  assert.ok(allowedButton)
  assert.doesNotMatch(allowedButton, /\bdisabled=""/)
})

test('treats API-valid prototype-named scopes as ordinary idle scopes in the panel', () => {
  for (const scope of ['constructor', 'toString', '__proto__']) {
    const bound = bindExtractionProfileResponse({
      profile,
      version: 3,
      sha256: fullHash,
      pinned: false,
      locked: false,
      history: [],
    }, scope)
    const view = resolveExtractionProfileView({
      graphScope: scope,
      meta: bound.meta,
      draft: bound.draft,
      state: { scope, loading: false, error: '' },
      saving: Boolean(getExtractionProfileSave(new Map(), scope)),
      savingScope: scope,
      error: getExtractionProfileError(new Map(), scope),
      errorScope: scope,
      canWrite: true,
    })
    assert.equal(view.saving, false)
    assert.equal(view.canSubmit, true)

    const markup = renderPanel({
      graphScope: scope,
      extractionProfileDraft: bound.draft,
      extractionProfileMeta: bound.meta,
      extractionProfileState: view.state,
      extractionProfileCanSubmit: view.canSubmit,
    })
    const submit = markup.match(/<button\b[^>]*type="submit"[^>]*>[\s\S]*?<\/button>/)?.[0] ?? ''
    assert.ok(submit)
    assert.doesNotMatch(submit, /\bdisabled=""/)
    const textareas = detailsMarkup(markup).body.match(/<textarea\b[^>]*>/g) ?? []
    assert.equal(textareas.length, 4)
    for (const textarea of textareas) assert.doesNotMatch(textarea, /\breadonly=""/i)
  }
})

test('renders the current scope error while retaining a late failure from another scope separately', () => {
  let errors = withExtractionProfileError(new Map(), 'scope-b', 'B 合成保存失败。')
  errors = withExtractionProfileError(errors, 'scope-a', 'A 合成保存失败。')

  const boundB = bindExtractionProfileResponse({
    profile,
    version: 8,
    sha256: fullHash,
    pinned: false,
    locked: false,
    history: [],
  }, 'scope-b')
  const viewB = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundB.meta,
    draft: boundB.draft,
    state: { scope: 'scope-b', loading: false, error: '' },
    error: getExtractionProfileError(errors, 'scope-b'),
    errorScope: 'scope-b',
  })
  assert.equal(viewB.error, 'B 合成保存失败。')
  const markupB = renderPanel({
    graphScope: 'scope-b',
    extractionProfileDraft: boundB.draft,
    extractionProfileMeta: boundB.meta,
    extractionProfileError: viewB.error,
  })
  assert.match(markupB, /B 合成保存失败。/)
  assert.doesNotMatch(markupB, /A 合成保存失败。/)
  assert.equal(getExtractionProfileError(errors, 'scope-a'), 'A 合成保存失败。')
})

test('valid save wiring preserves existing parse, request, version, and pinning behavior', () => {
  const saveStart = mainSource.indexOf('async function createExtractionProfile(event)')
  const saveEnd = mainSource.indexOf('useEffect(() => {', saveStart)
  assert.ok(saveStart >= 0 && saveEnd > saveStart)
  const saveBody = mainSource.slice(saveStart, saveEnd)
  const permissionAt = saveBody.indexOf('graphProfileWrites')
  const scopeAt = saveBody.indexOf('const scope = graphScope.trim()')
  const parseAt = saveBody.indexOf('parseExtractionProfileDraft(extractionProfileDraft)')
  const requestAt = saveBody.indexOf('graphApi.createExtractionProfile(scope, profile)')
  const guardAt = saveBody.indexOf('isCurrentExtractionProfileRequest(')
  const applyAt = saveBody.indexOf('applyBoundExtractionProfile(bound)')
  assert.ok(permissionAt >= 0)
  assert.ok(permissionAt < parseAt)
  assert.ok(scopeAt >= 0 && scopeAt < parseAt && parseAt < requestAt)
  assert.ok(requestAt < guardAt && guardAt < applyAt)
  assert.doesNotMatch(saveBody, /setToast/)

  const renderStart = mainSource.indexOf('<TabsContent value="profile">')
  const renderEnd = mainSource.indexOf('</TabsContent>', renderStart)
  const profileTab = mainSource.slice(renderStart, renderEnd)
  assert.match(profileTab, /<ExtractionProfilePanel/)
  assert.match(profileTab, /onSubmit=\{createExtractionProfile\}/)
  assert.match(profileTab, /onReload=\{reloadExtractionProfile\}/)
  assert.match(profileTab, /graphProfileLocked=\{graphProfileLocked\}/)
  assert.match(profileTab, /canManageGraphProfile=\{canManageGraphProfile\}/)
})
