import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let ScenarioRowActions
let scenarioActionKey
let scenarioDeactivateConfirmation
let scenarioPrimaryAction
let scenarioSecondaryActions

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui', '@radix-ui/react-dropdown-menu'] },
  })
  ;({
    ScenarioRowActions,
    scenarioActionKey,
    scenarioDeactivateConfirmation,
    scenarioPrimaryAction,
    scenarioSecondaryActions,
  } = await vite.ssrLoadModule('/src/ScenarioRowActions.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const rowActionsSource = readFileSync(new URL('../src/ScenarioRowActions.jsx', import.meta.url), 'utf8')
const rowActionsCss = readFileSync(new URL('../src/ScenarioRowActions.css', import.meta.url), 'utf8')

function scenarioFixture(overrides = {}) {
  return {
    template_id: 'synthetic-template-1',
    name: '合成场景',
    description: '合成说明',
    version: 1,
    status: 'published',
    updated_at: '2026-01-02T03:04:05Z',
    initial_situation: {},
    forces: [],
    ...overrides,
  }
}

function renderActions(props = {}) {
  return renderToStaticMarkup(React.createElement(ScenarioRowActions, {
    scenario: scenarioFixture(),
    canManageScenarios: true,
    canReviewScenarios: false,
    ...props,
  }))
}

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim()
}

function buttons(markup) {
  return [...markup.matchAll(/<button\b[^>]*>[\s\S]*?<\/button>/g)].map((match) => match[0])
}

function findButton(markup, label) {
  return buttons(markup).find((button) => visibleText(button).includes(label)) ?? null
}

function isDisabled(button) {
  return /\sdisabled(?:=""|=|\s|>)/.test(button)
}

function trigger(markup) {
  return buttons(markup).find((button) => button.includes('aria-haspopup="menu"')) ?? null
}

test('draft primary submit action is prominent and secondary actions stay in the menu', () => {
  const markup = renderActions({ scenario: scenarioFixture({ status: 'draft', version: 2 }) })
  const submit = findButton(markup, '提交审核')

  assert.ok(submit, 'draft managers should get the primary submit action')
  assert.match(submit, /openui-button-base-primary/)
  assert.equal(isDisabled(submit), false)
  for (const secondaryLabel of ['复制为新版本', '停用版本', '查看差异']) {
    assert.equal(findButton(markup, secondaryLabel), null, `${secondaryLabel} must not render inline`)
  }
  const menuTrigger = trigger(markup)
  assert.ok(menuTrigger, 'draft rows with version diff still expose the secondary menu')
  assert.match(menuTrigger, /aria-label="更多操作：合成场景 v2"/)
  assert.match(menuTrigger, /aria-expanded="false"/)
})

test('primary lifecycle action follows phase and role permissions exactly', () => {
  const draftWithManager = renderActions({ scenario: scenarioFixture({ status: 'draft' }) })
  assert.ok(findButton(draftWithManager, '提交审核'))
  assert.equal(trigger(draftWithManager), null, 'v1 draft has no secondary menu actions')

  const draftWithReviewer = renderActions({
    scenario: scenarioFixture({ status: 'draft' }),
    canManageScenarios: false,
    canReviewScenarios: true,
  })
  assert.equal(draftWithReviewer, '')

  const reviewWithReviewer = renderActions({
    scenario: scenarioFixture({ status: 'in_review' }),
    canManageScenarios: false,
    canReviewScenarios: true,
  })
  const review = findButton(reviewWithReviewer, '审核')
  assert.ok(review)
  assert.match(review, /openui-button-base-primary/)
  assert.equal(trigger(reviewWithReviewer), null)

  const reviewWithManagerOnly = renderActions({
    scenario: scenarioFixture({ status: 'in_review' }),
    canManageScenarios: true,
    canReviewScenarios: false,
  })
  assert.equal(reviewWithManagerOnly, '', 'data managers without reviewer role cannot review')

  const approved = renderActions({ scenario: scenarioFixture({ status: 'approved' }) })
  const publish = findButton(approved, '发布版本')
  assert.ok(publish)
  assert.match(publish, /openui-button-base-primary/)
  const approvedMenu = trigger(approved)
  assert.ok(approvedMenu, 'approved managers get clone in the menu')
  assert.equal(findButton(approved, '复制为新版本'), null)

  const publishedManager = renderActions({ scenario: scenarioFixture({ status: 'published' }) })
  assert.equal(findButton(publishedManager, '提交审核'), null)
  assert.equal(findButton(publishedManager, '审核'), null)
  assert.equal(findButton(publishedManager, '发布版本'), null)
  assert.ok(trigger(publishedManager))

  for (const status of ['inactive', 'rejected']) {
    const managerMarkup = renderActions({ scenario: scenarioFixture({ status }) })
    assert.ok(trigger(managerMarkup), `${status} managers can clone via the menu`)
  }

  const publishedViewer = renderActions({
    scenario: scenarioFixture({ status: 'published' }),
    canManageScenarios: false,
    canReviewScenarios: false,
  })
  assert.equal(publishedViewer, '', 'read-only viewers get no row actions on v1')
  const publishedViewerV2 = renderActions({
    scenario: scenarioFixture({ status: 'published', version: 2 }),
    canManageScenarios: false,
    canReviewScenarios: false,
  })
  assert.ok(trigger(publishedViewerV2), 'version diff remains available to viewers via the menu')
})

test('secondary helpers keep clone, diff, and destructive deactivate conditions', () => {
  const published = scenarioFixture({ status: 'published', version: 3 })
  assert.deepEqual(
    scenarioSecondaryActions(published, { canManageScenarios: true }).map((action) => ({
      key: action.key,
      label: action.label,
      destructive: action.destructive,
      disabled: action.disabled,
    })),
    [
      { key: 'clone', label: '复制为新版本', destructive: false, disabled: false },
      { key: 'diff', label: '查看差异', destructive: false, disabled: false },
      { key: 'deactivate', label: '停用版本', destructive: true, disabled: false },
    ],
  )

  assert.deepEqual(
    scenarioSecondaryActions(scenarioFixture({ status: 'published', version: 1 }), {
      canManageScenarios: true,
      scenarioAction: scenarioActionKey(published, 'publish'),
      scenarioDiffLoading: true,
    }).map((action) => ({ key: action.key, disabled: action.disabled })),
    [
      { key: 'clone', disabled: true },
      { key: 'deactivate', disabled: true },
    ],
  )

  const duringAction = scenarioSecondaryActions(published, {
    canManageScenarios: true,
    scenarioAction: scenarioActionKey(published, 'publish'),
    scenarioDiffLoading: false,
  })
  assert.equal(duringAction.find((action) => action.key === 'clone').disabled, true)
  assert.equal(duringAction.find((action) => action.key === 'deactivate').disabled, true)
  assert.equal(duringAction.find((action) => action.key === 'diff').disabled, false)

  const duringDeactivate = scenarioSecondaryActions(published, {
    canManageScenarios: true,
    scenarioAction: scenarioActionKey(published, 'deactivate'),
  })
  assert.equal(duringDeactivate.find((action) => action.key === 'deactivate').label, '停用中…')
  assert.equal(duringDeactivate.find((action) => action.key === 'deactivate').disabled, true)

  assert.deepEqual(
    scenarioSecondaryActions(scenarioFixture({ status: 'draft', version: 2 }), {
      canManageScenarios: true,
    }).map((action) => action.key),
    ['diff'],
  )
  assert.deepEqual(
    scenarioSecondaryActions(scenarioFixture({ status: 'published', version: 1 }), {
      canManageScenarios: false,
    }),
    [],
  )

  assert.equal(scenarioPrimaryAction(published, { canManageScenarios: true }), null)
  assert.deepEqual(
    scenarioPrimaryAction(scenarioFixture({ status: 'draft' }), { canManageScenarios: true }),
    { key: 'submit', label: '提交审核', loadingLabel: '提交中…' },
  )
})

test('deactivate confirmation names the target and version before any request', () => {
  const confirmation = scenarioDeactivateConfirmation(scenarioFixture({
    name: '目标场景',
    version: 4,
    template_id: 'template-target-4',
  }))
  assert.equal(confirmation.title, '停用场景版本「目标场景」v4')
  assert.equal(confirmation.target, '目标场景 · v4')
  assert.equal(confirmation.templateLabel, '模板 ID：template-target-4')
  assert.match(confirmation.impact, /已有快照和任务不会被修改/)
  assert.match(confirmation.impact, /新任务将不能再使用该版本/)

  const requestStart = mainSource.indexOf('function requestDeactivateScenario(scenario, triggerElement = null)')
  const requestEnd = mainSource.indexOf('async function confirmDeactivateScenario()', requestStart)
  assert.notEqual(requestStart, -1)
  assert.notEqual(requestEnd, -1)
  const requestBody = mainSource.slice(requestStart, requestEnd)
  assert.match(requestBody, /setScenarioDeactivateTarget\(/)
  assert.doesNotMatch(requestBody, /scenariosApi\.deactivate|window\.confirm/)

  const confirmStart = requestEnd
  const confirmEnd = mainSource.indexOf('async function openDocumentDialog()', confirmStart)
  assert.notEqual(confirmEnd, -1)
  const confirmBody = mainSource.slice(confirmStart, confirmEnd)
  assert.match(confirmBody, /await scenariosApi\.deactivate\(target\.templateId, target\.version\)/)
  assert.match(confirmBody, /await scenariosApi\.list\(scenarioSearch\.trim\(\)\)/)
  assert.match(confirmBody, /setToast\(`v\$\{target\.version\} 已停用`\)/)

  const modalStart = mainSource.indexOf('{scenarioDeactivateTarget && <Modal')
  const modalEnd = mainSource.indexOf('{scenarioDiff && <Modal', modalStart)
  assert.notEqual(modalStart, -1)
  assert.notEqual(modalEnd, -1)
  const modalSource = mainSource.slice(modalStart, modalEnd)
  assert.match(modalSource, /title=\{scenarioDeactivateDetails\.title\}/)
  assert.match(modalSource, /scenarioDeactivateDetails\.target/)
  assert.match(modalSource, /停用影响/)
  assert.match(modalSource, /buttonType="destructive"/)
  assert.match(modalSource, /onClick=\{\(\) => confirmDeactivateScenario\(\)\}/)
  assert.match(modalSource, /closeDisabled=\{scenarioDeactivatePending\}/)
  assert.match(modalSource, /onCloseAutoFocus=\{\(event\) => \{[\s\S]*?trigger\.focus\(\)/)
  assert.match(requestBody, /scenarioDeactivateReturnFocus\.current = triggerElement/)
  assert.match(mainSource, /setScenarioDeactivateTarget\(null\)/)
  assert.match(mainSource, /<ScenarioRowActions[\s\S]*?onDeactivate=\{requestDeactivateScenario\}/)
  assert.match(rowActionsSource, /buttonType=\{action\.destructive \? 'destructive' : 'normal'\}/)
  assert.match(rowActionsCss, /scenario-row-menu-item--danger/)
})

test('loading labels and disabled states stay scoped to the matching row action', () => {
  const draft = scenarioFixture({ status: 'draft', version: 2 })
  const submitting = renderActions({
    scenario: draft,
    scenarioAction: scenarioActionKey(draft, 'submit'),
  })
  const submit = findButton(submitting, '提交中…')
  assert.ok(submit)
  assert.equal(isDisabled(submit), true)

  const approved = scenarioFixture({ status: 'approved', version: 1 })
  const publishing = renderActions({
    scenario: approved,
    scenarioAction: scenarioActionKey(approved, 'publish'),
  })
  const publish = findButton(publishing, '发布中…')
  assert.ok(publish)
  assert.equal(isDisabled(publish), true)
  const disabledMenuTrigger = trigger(publishing)
  assert.ok(disabledMenuTrigger)
  assert.equal(isDisabled(disabledMenuTrigger), true)

  const reviewing = renderActions({
    scenario: scenarioFixture({ status: 'in_review' }),
    canManageScenarios: false,
    canReviewScenarios: true,
    scenarioReviewSaving: true,
  })
  const review = findButton(reviewing, '审核')
  assert.ok(review)
  assert.equal(isDisabled(review), true)

  const diffLoading = renderActions({
    scenario: scenarioFixture({ status: 'published', version: 2 }),
    canManageScenarios: false,
    scenarioDiffLoading: true,
  })
  const diffOnlyTrigger = trigger(diffLoading)
  assert.ok(diffOnlyTrigger)
  assert.equal(isDisabled(diffOnlyTrigger), true)
  assert.equal(
    scenarioSecondaryActions(scenarioFixture({ status: 'published', version: 2 }), {
      canManageScenarios: false,
      scenarioDiffLoading: true,
    })[0].disabled,
    true,
  )
})

test('logout reset clears pending deactivate confirmation state', () => {
  const resetStart = mainSource.indexOf('function resetPrivateWorkspaceState()')
  const resetEnd = mainSource.indexOf('function logout()', resetStart)
  assert.notEqual(resetStart, -1)
  assert.notEqual(resetEnd, -1)
  const resetBody = mainSource.slice(resetStart, resetEnd)
  assert.match(resetBody, /setScenarioDeactivateTarget\(null\)/)
})
