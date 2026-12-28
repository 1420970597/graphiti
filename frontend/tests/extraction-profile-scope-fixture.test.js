import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  bindExtractionProfileResponse,
  createEmptyExtractionProfileDraft,
  isCurrentExtractionProfileRequest,
  isExtractionProfileDraftCurrent,
  isExtractionProfileMetaCurrent,
  parseExtractionProfileDraft,
  resolveExtractionProfileView,
  shortenExtractionProfileHash,
} from '../src/graph-extraction-profile.js'

let vite
let ExtractionProfilePanel
let ExtractionProfileHashCopyControl

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'extraction-profile-scope-fixture-entrypoint',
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
  ;({
    ExtractionProfilePanel,
    ExtractionProfileHashCopyControl,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const hashA = 'a'.repeat(64)
const hashB = 'b'.repeat(64)
const syntheticProfileA = {
  schema_version: 1,
  entities: [{ name: 'Synthetic Facility', description: 'Synthetic unit.', properties: [] }],
  edges: [{ name: 'SYNTHETIC_LINK', description: 'Synthetic link.', properties: [] }],
  edge_type_map: [{ source_type: 'Synthetic Facility', target_type: 'Synthetic Facility', edge_types: ['SYNTHETIC_LINK'] }],
  custom_extraction_instructions: 'Extract only synthetic facts.',
}
const syntheticProfileB = {
  schema_version: 1,
  entities: [{ name: 'Synthetic Team', description: 'Synthetic team.', properties: [] }],
  edges: [],
  edge_type_map: [],
  custom_extraction_instructions: 'Use the synthetic scope rules.',
}

function response(profile, { version, sha256, locked = false } = {}) {
  return {
    profile,
    version,
    sha256,
    pinned: locked,
    locked,
    history: [],
  }
}

function panelProps({
  graphScope,
  meta = null,
  draft = createEmptyExtractionProfileDraft(graphScope),
  state = { scope: graphScope.trim(), loading: false, error: '' },
  ready,
  ...overrides
}) {
  return {
    graphScope,
    onGraphScopeChange: () => {},
    extractionProfileDraft: draft,
    onExtractionProfileDraftChange: () => {},
    extractionProfileMeta: meta,
    extractionProfileState: state,
    extractionProfileSaving: false,
    extractionProfileError: '',
    extractionProfileReady: ready,
    canManageGraphProfile: true,
    graphProfileLocked: Boolean(meta?.locked),
    sessionKey: 'synthetic-user',
    onReload: () => {},
    onSubmit: () => {},
    ...overrides,
  }
}

function walkElements(node, visit) {
  if (Array.isArray(node)) {
    for (const child of node) walkElements(child, visit)
    return
  }
  if (!React.isValidElement(node)) return
  visit(node)
  if (node.props && node.props.children !== undefined) {
    walkElements(node.props.children, visit)
  }
}

function findCopyControl(node) {
  let found = null
  walkElements(node, (element) => {
    if (found) return
    if (element.type === ExtractionProfileHashCopyControl) found = element
  })
  return found
}

function textOf(node) {
  if (Array.isArray(node)) return node.map(textOf).join('')
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (!React.isValidElement(node)) return ''
  return textOf(node.props.children)
}

function findCopyButton(tree) {
  let found = null
  walkElements(tree, (element) => {
    if (found) return
    if (element.props?.['aria-label'] === '复制完整 SHA-256 哈希') found = element
  })
  return found
}

function findFeedback(tree) {
  let found = null
  walkElements(tree, (element) => {
    if (found) return
    if (String(element.props?.className ?? '').includes('extraction-profile-copy-feedback')) {
      found = element
    }
  })
  return found
}

function createHookHarness(Component, initialProps) {
  const internals = React.__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE
  const slots = []
  let cursor = 0
  let currentProps = initialProps
  let mounted = true
  let tree = null
  let renderCount = 0
  let pendingEffects = []
  let unmountedUpdates = 0

  const dispatcher = {
    useState(initial) {
      const index = cursor++
      if (!(index in slots)) {
        slots[index] = {
          kind: 'state',
          value: typeof initial === 'function' ? initial() : initial,
        }
      }
      const slot = slots[index]
      const setState = (next) => {
        if (!mounted) {
          unmountedUpdates += 1
          return
        }
        const value = typeof next === 'function' ? next(slot.value) : next
        if (Object.is(value, slot.value)) return
        slot.value = value
        render()
      }
      return [slot.value, setState]
    },
    useRef(initial) {
      const index = cursor++
      if (!(index in slots)) slots[index] = { kind: 'ref', current: initial }
      return slots[index]
    },
    useId() {
      const index = cursor++
      if (!(index in slots)) slots[index] = { kind: 'id', value: `synthetic-id-${index}` }
      return slots[index].value
    },
    useEffect(effect, deps) {
      const index = cursor++
      if (!(index in slots)) {
        slots[index] = { kind: 'effect', initialized: false, deps: null, cleanup: null }
      }
      const slot = slots[index]
      const depsChanged = !slot.initialized
        || !deps
        || !slot.deps
        || deps.length !== slot.deps.length
        || deps.some((value, dependencyIndex) => !Object.is(value, slot.deps[dependencyIndex]))
      if (depsChanged) pendingEffects.push({ slot, effect, deps })
    },
  }

  function render() {
    const previousDispatcher = internals.H
    internals.H = dispatcher
    try {
      cursor = 0
      pendingEffects = []
      renderCount += 1
      tree = Component(currentProps)
    } finally {
      internals.H = previousDispatcher
    }
    const pending = pendingEffects
    pendingEffects = []
    for (const item of pending) {
      item.slot.cleanup?.()
      const cleanup = item.effect()
      item.slot.cleanup = typeof cleanup === 'function' ? cleanup : null
      item.slot.deps = item.deps
      item.slot.initialized = true
    }
    return tree
  }

  render()

  return {
    get tree() { return tree },
    get renderCount() { return renderCount },
    get unmountedUpdates() { return unmountedUpdates },
    update(nextProps) {
      currentProps = nextProps
      return render()
    },
    unmount() {
      if (!mounted) return
      mounted = false
      for (const slot of slots) {
        if (slot?.kind === 'effect') {
          slot.cleanup?.()
          slot.cleanup = null
        }
      }
    },
  }
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function flushPromises() {
  await Promise.resolve()
  await Promise.resolve()
  await new Promise((resolve) => setImmediate(resolve))
}

function installClipboard(t, initialClipboard) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  const setClipboard = (clipboard) => {
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      enumerable: true,
      value: { clipboard },
    })
  }
  setClipboard(initialClipboard)
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis, 'navigator', descriptor)
    else delete globalThis.navigator
  })
  return setClipboard
}

test('scope fixture hides A summary, hash, lock, and editable draft for delayed, failed, new-version, and empty B scopes', () => {
  const boundA = bindExtractionProfileResponse(
    response(syntheticProfileA, { version: 7, sha256: hashA, locked: true }),
    'scope-a',
  )
  assert.equal(boundA.meta.scope, 'scope-a')
  const markupA = renderToStaticMarkup(React.createElement(ExtractionProfilePanel, panelProps({
    graphScope: 'scope-a',
    meta: boundA.meta,
    draft: boundA.draft,
    ready: true,
  })))
  assert.match(markupA, new RegExp(shortenExtractionProfileHash(hashA)))
  assert.equal(markupA.includes(hashA), false)
  assert.match(markupA, /当前配置摘要/)
  assert.match(markupA, /仅影响当前图谱范围/)
  assert.match(markupA, /已锁定，不可修改/)
  assert.match(markupA, /复制完整 SHA-256 哈希/)
  const copyControlA = findCopyControl(ExtractionProfilePanel(panelProps({
    graphScope: 'scope-a',
    meta: boundA.meta,
    draft: boundA.draft,
    ready: true,
  })))
  assert.ok(copyControlA)
  const keyA = copyControlA.key

  const delayedBView = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: 'scope-b', loading: true, error: '' },
  })
  assert.equal(delayedBView.meta, null)
  assert.equal(delayedBView.locked, false)
  assert.equal(delayedBView.ready, false)
  assert.equal(delayedBView.canSubmit, false)
  assert.equal(delayedBView.draft.entities, '')
  assert.equal(isExtractionProfileMetaCurrent(boundA.meta, 'scope-b'), false)
  assert.equal(isExtractionProfileDraftCurrent(boundA.draft, 'scope-b'), false)

  const delayedBMarkup = renderToStaticMarkup(React.createElement(ExtractionProfilePanel, panelProps({
    graphScope: 'scope-b',
    meta: boundA.meta,
    draft: boundA.draft,
    state: delayedBView.state,
    ready: delayedBView.ready,
  })))
  assert.doesNotMatch(delayedBMarkup, /SHA-256|复制完整 SHA-256 哈希|仅影响当前图谱范围|当前配置摘要|已锁定，不可修改/)
  assert.doesNotMatch(delayedBMarkup, /Synthetic Facility|Extract only synthetic facts/)
  assert.match(delayedBMarkup, /正在读取抽取配置…/)
  assert.match(delayedBMarkup, /当前图谱范围的抽取配置已成功加载/)
  assert.match(delayedBMarkup, /type="submit"[^>]*disabled=""/)
  for (const textarea of delayedBMarkup.match(/<textarea\b[^>]*>/g) ?? []) {
    assert.match(textarea, /\breadonly=""/i)
  }
  assert.equal(delayedBView.canSubmit, false)

  const failedBView = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: 'scope-b', loading: false, error: '读取合成配置失败。' },
  })
  const failedBMarkup = renderToStaticMarkup(React.createElement(ExtractionProfilePanel, panelProps({
    graphScope: 'scope-b',
    meta: failedBView.meta,
    draft: failedBView.draft,
    state: failedBView.state,
    ready: failedBView.ready,
  })))
  assert.doesNotMatch(failedBMarkup, /SHA-256|复制完整 SHA-256 哈希|仅影响当前图谱范围|当前配置摘要/)
  assert.match(failedBMarkup, /读取合成配置失败。/)
  assert.match(failedBMarkup, /type="submit"[^>]*disabled=""/)
  assert.equal(failedBView.canSubmit, false)

  const boundB = bindExtractionProfileResponse(
    response(syntheticProfileB, { version: 8, sha256: hashB }),
    'scope-b',
  )
  const newVersionBView = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundB.meta,
    draft: boundB.draft,
    state: { scope: 'scope-b', loading: false, error: '' },
  })
  assert.equal(newVersionBView.ready, true)
  assert.equal(newVersionBView.locked, false)
  assert.equal(newVersionBView.canSubmit, true)
  assert.equal(isCurrentExtractionProfileRequest('scope-b', 'scope-b', 2, 2, 5, 5), true)
  assert.equal(isCurrentExtractionProfileRequest('scope-b', 'scope-b', 2, 3, 5, 5), false)
  assert.equal(isCurrentExtractionProfileRequest('scope-b', 'scope-b', 2, 2, 5, 6), false)
  assert.deepEqual(parseExtractionProfileDraft(newVersionBView.draft), {
    schema_version: 1,
    entities: syntheticProfileB.entities,
    edges: [],
    edge_type_map: [],
    custom_extraction_instructions: 'Use the synthetic scope rules.',
  })

  const newVersionBMarkup = renderToStaticMarkup(React.createElement(ExtractionProfilePanel, panelProps({
    graphScope: 'scope-b',
    meta: newVersionBView.meta,
    draft: newVersionBView.draft,
    ready: newVersionBView.ready,
  })))
  assert.match(newVersionBMarkup, new RegExp(shortenExtractionProfileHash(hashB)))
  assert.doesNotMatch(newVersionBMarkup, new RegExp(shortenExtractionProfileHash(hashA)))
  assert.doesNotMatch(newVersionBMarkup, /已锁定，不可修改|图谱范围已锁定/)
  assert.match(newVersionBMarkup, /创建新版本/)
  assert.match(newVersionBMarkup, /type="submit"/)
  const copyControlB = findCopyControl(ExtractionProfilePanel(panelProps({
    graphScope: 'scope-b',
    meta: newVersionBView.meta,
    draft: newVersionBView.draft,
    ready: newVersionBView.ready,
  })))
  assert.ok(copyControlB)
  assert.notEqual(copyControlB.key, keyA)
  assert.notEqual(
    findCopyControl(ExtractionProfilePanel(panelProps({
      graphScope: 'scope-a',
      meta: boundA.meta,
      draft: boundA.draft,
      ready: true,
    }))).key,
    findCopyControl(ExtractionProfilePanel(panelProps({
      graphScope: 'scope-b',
      meta: newVersionBView.meta,
      draft: newVersionBView.draft,
      ready: newVersionBView.ready,
    }))).key,
  )

  const emptyView = resolveExtractionProfileView({
    graphScope: '   ',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: '', loading: false, error: '请先填写图谱范围。' },
  })
  const emptyMarkup = renderToStaticMarkup(React.createElement(ExtractionProfilePanel, panelProps({
    graphScope: '   ',
    meta: emptyView.meta,
    draft: emptyView.draft,
    state: emptyView.state,
    ready: emptyView.ready,
  })))
  assert.doesNotMatch(emptyMarkup, /SHA-256|复制完整 SHA-256 哈希|仅影响当前图谱范围|当前配置摘要|已锁定，不可修改/)
  assert.match(emptyMarkup, /请先填写图谱范围。/)
  assert.match(emptyMarkup, /type="submit"[^>]*disabled=""/)
  assert.equal(emptyView.ready, false)
  assert.equal(emptyView.canSubmit, false)

  const saveStart = mainSource.indexOf('async function createExtractionProfile(event)')
  const saveEnd = mainSource.indexOf('useEffect(() => {', saveStart)
  const saveBody = mainSource.slice(saveStart, saveEnd)
  assert.match(saveBody, /prepareExtractionProfileSubmit\(\{/)
  assert.match(saveBody, /currentScope: extractionProfileScope\.current/)
  assert.match(saveBody, /saves: extractionProfileSavingRef\.current/)
  assert.match(saveBody, /meta: extractionProfileMeta/)
  assert.match(saveBody, /draft: extractionProfileDraft/)
  assert.match(saveBody, /canWrite/)
  assert.match(saveBody, /sessionEpoch\.current/)
})

test('delayed clipboard settlement from A does not pollute B or a new version, while B copy succeeds or fails locally', async (t) => {
  const clipboardWrites = []
  const deferredWrites = []
  const setClipboard = installClipboard(t, {
    writeText: (value) => {
      clipboardWrites.push(value)
      const pending = deferred()
      deferredWrites.push(pending)
      return pending.promise
    },
  })

  const boundA = bindExtractionProfileResponse(
    response(syntheticProfileA, { version: 7, sha256: hashA }),
    'scope-a',
  )
  const boundB = bindExtractionProfileResponse(
    response(syntheticProfileB, { version: 8, sha256: hashB }),
    'scope-b',
  )
  const panelA = ExtractionProfilePanel(panelProps({
    graphScope: 'scope-a',
    meta: boundA.meta,
    draft: boundA.draft,
    ready: true,
  }))
  const copyElementA = findCopyControl(panelA)
  assert.ok(copyElementA)
  const rendererA = createHookHarness(ExtractionProfileHashCopyControl, copyElementA.props)
  const buttonA = findCopyButton(rendererA.tree)
  assert.ok(buttonA)
  assert.equal(buttonA.props.disabled, false)

  buttonA.props.onClick()
  buttonA.props.onClick()
  assert.equal(clipboardWrites.length, 1)
  assert.equal(clipboardWrites[0], hashA)
  const copyingButtonA = findCopyButton(rendererA.tree)
  assert.equal(copyingButtonA.props.disabled, true)
  assert.match(textOf(rendererA.tree), /正在复制…/)
  assert.match(textOf(rendererA.tree), /正在复制完整 SHA-256 哈希…/)

  const panelB = ExtractionProfilePanel(panelProps({
    graphScope: 'scope-b',
    meta: boundB.meta,
    draft: boundB.draft,
    ready: true,
  }))
  const copyElementB = findCopyControl(panelB)
  assert.ok(copyElementB)
  assert.notEqual(copyElementB.key, copyElementA.key)
  rendererA.unmount()
  const renderCountAfterUnmountA = rendererA.renderCount
  const writesBeforeB = clipboardWrites.length
  const rendererB = createHookHarness(ExtractionProfileHashCopyControl, copyElementB.props)
  assert.equal(findCopyButton(rendererB.tree).props.disabled, false)
  assert.equal(findFeedback(rendererB.tree), null)
  assert.doesNotMatch(textOf(rendererB.tree), /已复制|复制失败|正在复制/)

  const writesAfterBReady = clipboardWrites.length
  deferredWrites[0].resolve()
  await flushPromises()
  assert.equal(rendererA.renderCount, renderCountAfterUnmountA)
  assert.equal(rendererA.unmountedUpdates, 0)
  assert.equal(clipboardWrites.length, writesAfterBReady)
  assert.equal(findFeedback(rendererB.tree), null)
  assert.doesNotMatch(textOf(rendererB.tree), /已复制|复制失败/)

  const buttonB = findCopyButton(rendererB.tree)
  assert.equal(buttonB.props.disabled, false)
  buttonB.props.onClick()
  assert.equal(clipboardWrites.length, writesBeforeB + 1)
  assert.equal(clipboardWrites.at(-1), hashB)
  const pendingB = deferredWrites.at(-1)
  pendingB.resolve()
  await flushPromises()
  const feedbackSuccessB = findFeedback(rendererB.tree)
  assert.ok(feedbackSuccessB)
  assert.equal(feedbackSuccessB.props.role, 'status')
  assert.match(textOf(rendererB.tree), /已复制完整 SHA-256 哈希。/)
  assert.equal(findCopyButton(rendererB.tree).props.disabled, false)

  const rendererAReject = createHookHarness(ExtractionProfileHashCopyControl, copyElementA.props)
  const buttonAReject = findCopyButton(rendererAReject.tree)
  buttonAReject.props.onClick()
  assert.equal(clipboardWrites.at(-1), hashA)
  const pendingAReject = deferredWrites.at(-1)
  const renderCountAReject = rendererAReject.renderCount
  rendererAReject.unmount()
  pendingAReject.reject(new Error('synthetic denied'))
  await flushPromises()
  assert.equal(rendererAReject.renderCount, renderCountAReject)
  assert.equal(rendererAReject.unmountedUpdates, 0)
  assert.equal(findFeedback(rendererB.tree).props.role, 'status')
  assert.doesNotMatch(textOf(rendererB.tree), /复制失败|alert/)

  const newVersionSameScope = bindExtractionProfileResponse(
    response(syntheticProfileB, { version: 9, sha256: hashB }),
    'scope-b',
  )
  const panelNewVersion = ExtractionProfilePanel(panelProps({
    graphScope: 'scope-b',
    meta: newVersionSameScope.meta,
    draft: newVersionSameScope.draft,
    ready: true,
  }))
  const copyElementNewVersion = findCopyControl(panelNewVersion)
  assert.ok(copyElementNewVersion)
  assert.notEqual(copyElementNewVersion.key, copyElementB.key)

  const rendererFail = createHookHarness(ExtractionProfileHashCopyControl, {
    fullHash: hashB,
    shortHash: shortenExtractionProfileHash(hashB),
  })
  setClipboard({ writeText: async () => { throw new Error('synthetic clipboard denied') } })
  findCopyButton(rendererFail.tree).props.onClick()
  await flushPromises()
  const feedbackFailure = findFeedback(rendererFail.tree)
  assert.ok(feedbackFailure)
  assert.equal(feedbackFailure.props.role, 'alert')
  assert.match(textOf(rendererFail.tree), /复制失败，请确认浏览器允许访问剪贴板后重试。/)
  assert.equal(findCopyButton(rendererFail.tree).props.disabled, false)
  rendererFail.unmount()

  const rendererMissing = createHookHarness(ExtractionProfileHashCopyControl, {
    fullHash: hashB,
    shortHash: shortenExtractionProfileHash(hashB),
  })
  setClipboard(undefined)
  findCopyButton(rendererMissing.tree).props.onClick()
  await flushPromises()
  const feedbackMissing = findFeedback(rendererMissing.tree)
  assert.ok(feedbackMissing)
  assert.equal(feedbackMissing.props.role, 'alert')
  assert.match(textOf(rendererMissing.tree), /复制失败，请确认浏览器允许访问剪贴板后重试。/)
  assert.match(textOf(rendererMissing.tree), /剪贴板/)
  rendererMissing.unmount()
})
