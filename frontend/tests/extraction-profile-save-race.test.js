import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import {
  beginExtractionProfileSave,
  bindExtractionProfileResponse,
  compareExtractionProfileMeta,
  finishExtractionProfileSave,
  getExtractionProfileError,
  getExtractionProfileSave,
  isCurrentExtractionProfileRequest,
  isExtractionProfileSaving,
  prepareExtractionProfileSubmit,
  resolveExtractionProfileSaveSettlement,
  resolveExtractionProfileView,
  shouldApplyExtractionProfileMeta,
  withExtractionProfileError,
} from '../src/graph-extraction-profile.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

function digest(version) {
  return String(version).padStart(64, 'd')
}

function boundProfile(scope, version, { locked = false, name = `Synthetic-${version}` } = {}) {
  return bindExtractionProfileResponse({
    profile: {
      schema_version: 1,
      entities: [{ name, description: 'Synthetic type.', properties: [] }],
      edges: [],
      edge_type_map: [],
      custom_extraction_instructions: '',
    },
    version,
    sha256: digest(version),
    locked,
  }, scope)
}

function createSubmitter(saves, posts) {
  return function submit({
    scope,
    bound,
    requestId,
    session = 1,
    currentScope = scope,
    canWrite = true,
    loading = false,
  }) {
    const preparation = prepareExtractionProfileSubmit({
      saves,
      scope,
      session,
      requestId,
      currentScope,
      meta: bound.meta,
      draft: bound.draft,
      loading,
      canWrite,
    })
    if (preparation.started) posts.push({ scope, session, requestId })
    return preparation
  }
}

test('prototype-named scopes are ordinary save keys in Maps and own-key objects', () => {
  const prototypeNames = ['constructor', 'toString', '__proto__', 'hasOwnProperty']
  for (const scope of prototypeNames) {
    assert.equal(getExtractionProfileSave(new Map(), scope), null)
    assert.equal(getExtractionProfileSave({}, scope), null)
    assert.equal(isExtractionProfileSaving(new Map(), scope, 1), false)
  }

  const saves = new Map()
  assert.equal(beginExtractionProfileSave(saves, { scope: 'constructor', session: 1, requestId: 11 }), true)
  assert.equal(isExtractionProfileSaving(saves, 'constructor', 1), true)
  assert.equal(isExtractionProfileSaving(saves, 'constructor', 2), false)
  assert.equal(isExtractionProfileSaving(saves, 'toString', 1), false)
  assert.equal(finishExtractionProfileSave(saves, { scope: 'constructor', session: 1, requestId: 11 }), true)
  assert.equal(isExtractionProfileSaving(saves, 'constructor', 1), false)

  // Settling a prototype-named scope that was never started must not touch Object.prototype.
  assert.equal(finishExtractionProfileSave({}, { scope: '__proto__', session: 1, requestId: 1 }), false)
  assert.equal(Object.hasOwn(Object.prototype, 'requestId'), false)
})

test('a late failure for one scope leaves another scope error intact', () => {
  let errors = new Map()
  errors = withExtractionProfileError(errors, 'scope-b', 'B 合成保存失败。')
  errors = withExtractionProfileError(errors, 'scope-a', 'A 合成保存失败。')
  assert.equal(getExtractionProfileError(errors, 'scope-b'), 'B 合成保存失败。')
  assert.equal(getExtractionProfileError(errors, 'scope-a'), 'A 合成保存失败。')
  assert.equal(getExtractionProfileError(errors, 'scope-c'), '')

  errors = withExtractionProfileError(errors, 'scope-a', '')
  assert.equal(getExtractionProfileError(errors, 'scope-a'), '')
  assert.equal(getExtractionProfileError(errors, 'scope-b'), 'B 合成保存失败。')

  assert.equal(getExtractionProfileError(new Map(), 'constructor'), '')
  assert.equal(getExtractionProfileError({}, 'toString'), '')
  const prototypeKeyErrors = withExtractionProfileError(new Map(), '__proto__', '原型范围失败。')
  assert.equal(getExtractionProfileError(prototypeKeyErrors, '__proto__'), '原型范围失败。')
  assert.equal(getExtractionProfileError(prototypeKeyErrors, 'constructor'), '')
})

test('an unusable save response leaves a newer read valid, while older saves cannot replace a newer version', () => {
  const currentA = boundProfile('scope-a', 7).meta
  const unbindable = resolveExtractionProfileSaveSettlement({
    currentMeta: currentA,
    bound: bindExtractionProfileResponse({ profile: 'invalid' }, 'scope-a'),
    scope: 'scope-a',
  })
  assert.equal(unbindable.apply, false)
  assert.equal(unbindable.invalidateRead, false)
  assert.match(unbindable.error, /保存响应格式无效/)

  // The GET issued while A was saving is still current and may apply its result.
  const readRequestId = 2
  assert.equal(isCurrentExtractionProfileRequest(
    'scope-a', 'scope-a', readRequestId, readRequestId, 1, 1,
  ), true)
  const readBound = boundProfile('scope-a', 8)
  assert.equal(shouldApplyExtractionProfileMeta(currentA, readBound.meta, 'scope-a'), true)

  const stale = resolveExtractionProfileSaveSettlement({
    currentMeta: boundProfile('scope-a', 9).meta,
    bound: boundProfile('scope-a', 8),
    scope: 'scope-a',
  })
  assert.equal(stale.apply, false)
  assert.equal(stale.invalidateRead, true)
  assert.equal(stale.error, '')

  const newer = resolveExtractionProfileSaveSettlement({
    currentMeta: boundProfile('scope-a', 9).meta,
    bound: boundProfile('scope-a', 10),
    scope: 'scope-a',
  })
  assert.equal(newer.apply, true)
  assert.equal(newer.invalidateRead, true)

  // A legitimate first empty profile (profile: null) still applies.
  const firstEmptyVersion = resolveExtractionProfileSaveSettlement({
    currentMeta: null,
    bound: bindExtractionProfileResponse({ profile: null, version: 1 }, 'scope-a'),
    scope: 'scope-a',
  })
  assert.equal(firstEmptyVersion.apply, true)
})

test('a locked scope submit is rejected before a save token or API request exists', () => {
  const saves = new Map()
  const posts = []
  const submit = createSubmitter(saves, posts)
  const lockedA = boundProfile('scope-a', 7, { locked: true })

  const preparation = submit({ scope: 'scope-a', bound: lockedA, requestId: 1 })

  assert.equal(preparation.started, false)
  assert.match(preparation.blocker, /已锁定/)
  assert.deepEqual(posts, [])
  assert.equal(isExtractionProfileSaving(saves, 'scope-a', 1), false)
})

test('a pending A save survives A to B to A and blocks only the duplicate A submit', () => {
  const saves = new Map()
  const posts = []
  const submit = createSubmitter(saves, posts)
  const boundA = boundProfile('scope-a', 7)
  const boundB = boundProfile('scope-b', 3)

  assert.equal(submit({ scope: 'scope-a', bound: boundA, requestId: 1 }).started, true)
  assert.equal(isExtractionProfileSaving(saves, 'scope-a', 1), true)

  // B is an independent scope: it can start its own save while A is pending.
  assert.equal(submit({ scope: 'scope-b', bound: boundB, requestId: 2 }).started, true)

  // Back on A while A is still pending: the second submit never reaches the API.
  const duplicateA = submit({ scope: 'scope-a', bound: boundA, requestId: 3 })
  assert.equal(duplicateA.started, false)
  assert.match(duplicateA.blocker, /正在保存/)
  assert.deepEqual(posts.map((post) => post.scope), ['scope-a', 'scope-b'])

  assert.equal(finishExtractionProfileSave(saves, { scope: 'scope-a', session: 1, requestId: 1 }), true)
  assert.equal(submit({ scope: 'scope-a', bound: boundA, requestId: 4 }).started, true)
  assert.deepEqual(posts.map((post) => post.scope), ['scope-a', 'scope-b', 'scope-a'])
})

test('a failed or stale settlement keeps the in-flight token until its own request settles', () => {
  const saves = new Map()
  assert.equal(beginExtractionProfileSave(saves, { scope: 'scope-a', session: 1, requestId: 1 }), true)

  // A different request id or session cannot release A's token.
  assert.equal(finishExtractionProfileSave(saves, { scope: 'scope-a', session: 1, requestId: 2 }), false)
  assert.equal(finishExtractionProfileSave(saves, { scope: 'scope-a', session: 2, requestId: 1 }), false)
  assert.equal(isExtractionProfileSaving(saves, 'scope-a', 1), true)

  assert.equal(finishExtractionProfileSave(saves, { scope: 'scope-a', session: 1, requestId: 1 }), true)
  assert.equal(isExtractionProfileSaving(saves, 'scope-a', 1), false)
})

test('a new session owns an independent token for the same scope', () => {
  const saves = new Map()
  assert.equal(beginExtractionProfileSave(saves, { scope: 'scope-a', session: 1, requestId: 1 }), true)
  assert.equal(beginExtractionProfileSave(saves, { scope: 'scope-a', session: 2, requestId: 2 }), true)

  // The old session settles late and must not clear the new session's token.
  assert.equal(finishExtractionProfileSave(saves, { scope: 'scope-a', session: 1, requestId: 1 }), false)
  assert.equal(isExtractionProfileSaving(saves, 'scope-a', 2), true)
  assert.equal(finishExtractionProfileSave(saves, { scope: 'scope-a', session: 2, requestId: 2 }), true)
})

test('a settled save never replaces a newer visible profile version', () => {
  const current = boundProfile('scope-a', 8).meta
  const older = boundProfile('scope-a', 7).meta
  const newer = boundProfile('scope-a', 9).meta
  const elsewhere = boundProfile('scope-b', 12).meta

  assert.equal(compareExtractionProfileMeta(current, older), -1)
  assert.equal(compareExtractionProfileMeta(current, newer), 1)
  assert.equal(compareExtractionProfileMeta(current, boundProfile('scope-a', 8).meta), 0)

  assert.equal(shouldApplyExtractionProfileMeta(current, older, 'scope-a'), false)
  assert.equal(shouldApplyExtractionProfileMeta(current, newer, 'scope-a'), true)
  // Meta from another scope cannot downgrade this scope's view.
  assert.equal(shouldApplyExtractionProfileMeta(elsewhere, older, 'scope-a'), true)

  const sameVersionDifferentHash = { ...current, sha256: 'e'.repeat(64) }
  assert.equal(shouldApplyExtractionProfileMeta(current, sameVersionDifferentHash, 'scope-a'), false)
})

test('the panel view shares the locked, saving, loading, and permission submit decision', () => {
  const ready = boundProfile('scope-a', 7)
  const state = { scope: 'scope-a', loading: false, error: '' }
  const base = { graphScope: 'scope-a', meta: ready.meta, draft: ready.draft, state }

  assert.equal(resolveExtractionProfileView(base).canSubmit, true)

  const locked = resolveExtractionProfileView({
    ...base,
    meta: { ...ready.meta, locked: true },
  })
  assert.equal(locked.canSubmit, false)
  assert.match(locked.submitBlocker, /已锁定/)

  const saving = resolveExtractionProfileView({ ...base, saving: true, savingScope: 'scope-a' })
  assert.equal(saving.canSubmit, false)
  assert.match(saving.submitBlocker, /正在保存/)

  const savingElsewhere = resolveExtractionProfileView({ ...base, saving: true, savingScope: 'scope-b' })
  assert.equal(savingElsewhere.canSubmit, true)

  const loading = resolveExtractionProfileView({ ...base, state: { ...state, loading: true } })
  assert.equal(loading.canSubmit, false)

  const readOnly = resolveExtractionProfileView({ ...base, canWrite: false })
  assert.equal(readOnly.canSubmit, false)
  assert.match(readOnly.submitBlocker, /无图谱抽取配置修改权限/)
})

test('scope changes keep in-flight saves while invalidating only pending reads', () => {
  const updateStart = mainSource.indexOf('function updateGraphScope(nextScope)')
  const updateEnd = mainSource.indexOf('async function runGraphSearch(', updateStart)
  assert.ok(updateStart >= 0 && updateEnd > updateStart)
  const updateBody = mainSource.slice(updateStart, updateEnd)

  assert.match(updateBody, /extractionProfileRequest\.current \+= 1/)
  assert.doesNotMatch(updateBody, /extractionProfileSavingRef\.current\s*=/)
  assert.doesNotMatch(updateBody, /extractionProfileSaveRequest\.current\s*\+=/)
  assert.doesNotMatch(updateBody, /setExtractionProfileSaving\(/)
  assert.doesNotMatch(updateBody, /setExtractionProfileSavingScope\(/)

  const saveStart = mainSource.indexOf('async function createExtractionProfile(event)')
  const saveEnd = mainSource.indexOf('useEffect(() => {', saveStart)
  const saveBody = mainSource.slice(saveStart, saveEnd)
  const prepareAt = saveBody.indexOf('prepareExtractionProfileSubmit(')
  const requestAt = saveBody.indexOf('graphApi.createExtractionProfile(scope, profile)')
  const settleAt = saveBody.indexOf('resolveExtractionProfileSaveSettlement(')
  const finishAt = saveBody.indexOf('finishExtractionProfileSave(')
  assert.ok(prepareAt >= 0 && prepareAt < requestAt)
  assert.ok(requestAt < settleAt && settleAt < finishAt)
  assert.match(saveBody, /isCurrentExtractionProfileRequest\(/)

  const invalidateStart = mainSource.indexOf('function invalidateSessionRequests()')
  const invalidateEnd = mainSource.indexOf('function resetPrivateWorkspaceState(', invalidateStart)
  const invalidateBody = mainSource.slice(invalidateStart, invalidateEnd)
  assert.match(invalidateBody, /extractionProfileSavingRef\.current\.clear\(\)/)
  assert.match(invalidateBody, /sessionEpoch\.current \+= 1/)
})
