import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  DEFAULT_WORKSPACE_DOCUMENT_TAB,
  WORKSPACE_BASE_TITLE,
  WORKSPACE_MAIN_CONTENT_ID,
  WORKSPACE_PAGE_FALLBACK_SELECTOR,
  WORKSPACE_PAGE_TITLE_SELECTOR,
  createWorkspaceFocusRequest,
  focusWorkspaceMain,
  focusWorkspacePage,
  handleWorkspaceLinkClick,
  isPlainWorkspaceLinkEvent,
  navigateWorkspaceRoute,
  pushWorkspaceLocation,
  workspaceDocumentTabFromParams,
  workspaceDocumentTabHash,
  workspaceDocumentTitle,
  workspaceLocationFromHash,
  workspaceRouteHash,
} from '../src/workspace-history.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

function sourceBetween(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function createFocusElement(name) {
  return {
    name,
    focused: 0,
    focus() {
      this.focused += 1
    },
  }
}

test('workspace navigation pushes only distinct valid routes', () => {
  const calls = []
  const history = {
    pushState(...args) {
      calls.push(args)
    },
  }
  const isRouteValid = (route) => ['overview', 'documents', 'settings'].includes(route)

  assert.equal(navigateWorkspaceRoute({
    history,
    currentRoute: 'overview',
    nextRoute: 'documents',
    isRouteValid,
  }), true)
  assert.deepEqual(calls, [[null, '', '#documents']])

  assert.equal(navigateWorkspaceRoute({
    history,
    currentRoute: 'documents',
    nextRoute: 'documents',
    isRouteValid,
  }), false)
  assert.equal(navigateWorkspaceRoute({
    history,
    currentRoute: 'documents',
    nextRoute: 'unknown',
    isRouteValid,
  }), false)
  assert.equal(navigateWorkspaceRoute({
    history,
    currentRoute: 'documents',
    nextRoute: 'settings',
    isRouteValid: null,
  }), false)
  assert.deepEqual(calls, [[null, '', '#documents']])
})

test('workspace focus prefers the page title and falls back to the main landmark', () => {
  const heading = createFocusElement('heading')
  const main = createFocusElement('main')
  const titleRoot = {
    queried: [],
    querySelector(selector) {
      this.queried.push(selector)
      if (selector === WORKSPACE_PAGE_TITLE_SELECTOR) return heading
      if (selector === WORKSPACE_PAGE_FALLBACK_SELECTOR) return main
      return null
    },
  }

  assert.equal(focusWorkspacePage(titleRoot), heading)
  assert.equal(heading.focused, 1)
  assert.equal(main.focused, 0)
  assert.deepEqual(titleRoot.queried, [WORKSPACE_PAGE_TITLE_SELECTOR])

  const fallbackRoot = {
    querySelector(selector) {
      return selector === WORKSPACE_PAGE_FALLBACK_SELECTOR ? main : null
    },
  }
  assert.equal(focusWorkspacePage(fallbackRoot), main)
  assert.equal(main.focused, 1)
  assert.equal(focusWorkspacePage(null), null)
})

test('workspace focus request waits for its own route commit and ignores stale requests', () => {
  const focusRequest = createWorkspaceFocusRequest()
  const heading = createFocusElement('heading')
  const main = createFocusElement('main')
  const rootsByPage = {
    overview: {
      querySelector(selector) {
        return selector === WORKSPACE_PAGE_TITLE_SELECTOR ? heading : null
      },
    },
    documents: {
      querySelector(selector) {
        return selector === WORKSPACE_PAGE_TITLE_SELECTOR ? heading : null
      },
    },
    settings: {
      querySelector(selector) {
        return selector === WORKSPACE_PAGE_FALLBACK_SELECTOR ? main : null
      },
    },
  }
  const focusedPages = []

  function commitPage(committedPage, authView = 'workspace') {
    if (authView !== 'workspace') {
      focusRequest.clear()
      return
    }
    if (!focusRequest.consume(committedPage)) return
    const target = focusWorkspacePage(rootsByPage[committedPage])
    if (target) focusedPages.push(target.name)
  }

  focusRequest.request('documents')
  commitPage('overview')
  assert.deepEqual(focusedPages, [])
  assert.equal(heading.focused, 0)

  commitPage('documents')
  assert.deepEqual(focusedPages, ['heading'])
  assert.equal(heading.focused, 1)
  commitPage('documents')
  assert.equal(heading.focused, 1)

  focusRequest.request('settings')
  commitPage('overview')
  assert.equal(main.focused, 0)
  commitPage('settings')
  assert.deepEqual(focusedPages, ['heading', 'main'])
  assert.equal(main.focused, 1)

  focusRequest.request('documents')
  focusRequest.request('settings')
  commitPage('documents')
  assert.equal(heading.focused, 1)
  commitPage('settings')
  assert.equal(main.focused, 2)

  focusRequest.request('documents')
  commitPage('documents', 'login')
  commitPage('documents')
  assert.equal(heading.focused, 1)
})

test('workspace routing keeps history, traversal, and focus changes gated on auth', () => {
  for (const helper of [
    'createWorkspaceFocusRequest',
    'focusWorkspaceMain',
    'focusWorkspacePage',
    'handleWorkspaceLinkClick',
    'navigateWorkspaceRoute',
    'pushWorkspaceLocation',
    'workspaceDocumentTabFromParams',
    'workspaceDocumentTabHash',
    'workspaceDocumentTitle',
    'workspaceLocationFromHash',
    'workspaceRouteHash',
  ]) {
    assert.match(mainSource, new RegExp(`\\b${helper}\\b`), `main.jsx should use ${helper}`)
  }
  assert.match(mainSource, /from '\.\/workspace-history\.js'/)
  assert.match(mainSource, /<h1 data-workspace-page-title tabIndex=\{-1\}>\{title\}<\/h1>/)
  assert.match(mainSource, /<main className="main-area" id="main-content" tabIndex=\{-1\}>/)
  assert.match(
    mainSource,
    /<a className="skip-link" href="#main-content" onClick=\{\(event\) => \{ if \(event\.defaultPrevented\) return; event\.preventDefault\(\); focusWorkspaceMain\(\) \}\}>跳到主要内容<\/a>/,
  )
  assert.ok(mainSource.indexOf('<a className="skip-link"') < mainSource.indexOf('<aside className="sidebar">'))
  assert.equal((mainSource.match(/handleWorkspaceLinkClick\(event/g) ?? []).length, 3)

  const routeEffect = sourceBetween(
    "if (authView !== 'workspace') return undefined\n    const handleHash",
    '}, [authView])',
  )
  assert.match(routeEffect, /const \{ route, params \} = workspaceLocationFromHash\(window\.location\.hash\)/)
  assert.match(routeEffect, /if \(!isWorkspaceRoute\(route\)\) return/)
  assert.match(routeEffect, /const nextTab = workspaceDocumentTabFromParams\(params, route\)/)
  assert.match(routeEffect, /if \(route === pageRef\.current && nextTab === documentTabRef\.current\) return/)
  assert.match(routeEffect, /pageFocusRequest\.current\.request\(route\)/)
  assert.match(routeEffect, /window\.addEventListener\('hashchange', handleHash\)/)
  assert.match(routeEffect, /window\.addEventListener\('popstate', handleHash\)/)
  assert.match(routeEffect, /const initialRoute = workspaceRouteFromHash\(window\.location\.hash\)/)
  assert.match(routeEffect, /const initialTab = workspaceDocumentTabFromHash\(window\.location\.hash\)/)
  assert.match(routeEffect, /pageFocusRequest\.current\.request\(initialRoute\)/)
  assert.match(routeEffect, /window\.history\.replaceState\(null, '', workspaceRouteHash\(/)
  assert.doesNotMatch(routeEffect, /pushState/)

  const focusEffect = sourceBetween(
    "  useEffect(() => {\n    if (authView !== 'workspace') {\n      pageFocusRequest.current.clear()",
    '}, [authView, page])',
  )
  assert.match(focusEffect, /if \(!pageFocusRequest\.current\.consume\(page\)\) return/)
  assert.match(focusEffect, /focusWorkspacePage\(\)/)
  assert.match(mainSource, /\}, \[authView, loginOpen, loginSaving, loginError\]\)/)

  const titleEffect = sourceBetween(
    "  useEffect(() => {\n    const titleTarget = globalThis.document",
    '}, [authView, activeNavigationLabel])',
  )
  assert.match(titleEffect, /titleTarget\.title = authView === 'workspace'/)
  assert.match(titleEffect, /workspaceDocumentTitle\(activeNavigationLabel\)/)

  const navigateBody = sourceBetween('  function navigate(route) {', '\n  }\n')
  assert.match(navigateBody, /navigateWorkspaceRoute\(\{/)
  assert.match(navigateBody, /history: window\.history/)
  assert.match(navigateBody, /currentRoute: pageRef\.current/)
  assert.match(navigateBody, /nextRoute: route/)
  assert.match(navigateBody, /isRouteValid: isWorkspaceRoute/)
  assert.match(navigateBody, /if \(!navigated\) return/)
  assert.match(navigateBody, /pageFocusRequest\.current\.request\(route\)/)
  assert.match(navigateBody, /setPage\(route\)/)
  assert.match(navigateBody, /const nextTab = route === 'documents' \? DEFAULT_WORKSPACE_DOCUMENT_TAB : documentTabRef\.current/)
  assert.doesNotMatch(navigateBody, /replaceState/)

  const tabBody = sourceBetween('  function changeDocumentTab(tab) {', '\n  }\n')
  assert.match(tabBody, /WORKSPACE_DOCUMENT_TABS\.includes\(tab\)/)
  assert.match(tabBody, /pushWorkspaceLocation\(\{/)
  assert.match(tabBody, /hash: workspaceDocumentTabHash\(tab\)/)
  assert.match(tabBody, /currentHash: window\.location\.hash/)
  assert.match(tabBody, /setDocumentTab\(tab\)/)
})

test('workspace hashes keep only the fixed document tab selection', () => {
  const location = workspaceLocationFromHash('#documents?tab=entities')
  assert.equal(location.route, 'documents')
  assert.equal(location.params.get('tab'), 'entities')
  assert.equal(workspaceDocumentTabFromParams(location.params, location.route), 'entities')

  for (const tab of ['documents', 'entities', 'profile']) {
    const hash = workspaceDocumentTabHash(tab)
    const restored = workspaceLocationFromHash(hash)
    assert.equal(
      workspaceDocumentTabFromParams(restored.params, restored.route),
      tab,
      `${tab} should survive a refresh`,
    )
  }
  assert.equal(workspaceDocumentTabHash(DEFAULT_WORKSPACE_DOCUMENT_TAB), '#documents')
  assert.equal(workspaceDocumentTabHash('entities'), '#documents?tab=entities')
  assert.deepEqual(
    [...workspaceLocationFromHash(workspaceDocumentTabHash('entities')).params.keys()],
    ['tab'],
  )
  assert.equal(
    workspaceDocumentTabFromParams(new URLSearchParams('tab=private-search-term'), 'documents'),
    'documents',
  )
  assert.equal(
    workspaceDocumentTabFromParams(new URLSearchParams('tab=entities'), 'review'),
    'documents',
  )
  assert.equal(workspaceRouteHash('documents'), '#documents')
  assert.equal(workspaceRouteHash('documents', { tab: 'profile' }), '#documents?tab=profile')
  assert.equal(workspaceRouteHash('documents', new URLSearchParams('tab=entities')), '#documents?tab=entities')
})

function linkEvent(overrides = {}) {
  return {
    defaultPrevented: false,
    button: 0,
    metaKey: false,
    ctrlKey: false,
    shiftKey: false,
    altKey: false,
    prevented: 0,
    preventDefault() {
      this.prevented += 1
    },
    ...overrides,
  }
}

test('workspace links only intercept plain primary clicks', () => {
  let navigations = 0
  const plain = linkEvent()
  assert.equal(isPlainWorkspaceLinkEvent(plain), true)
  assert.equal(handleWorkspaceLinkClick(plain, () => { navigations += 1 }), true)
  assert.equal(plain.prevented, 1)
  assert.equal(navigations, 1)

  for (const overrides of [
    { metaKey: true },
    { ctrlKey: true },
    { shiftKey: true },
    { altKey: true },
    { button: 1 },
    { defaultPrevented: true },
  ]) {
    const event = linkEvent(overrides)
    assert.equal(isPlainWorkspaceLinkEvent(event), false, JSON.stringify(overrides))
    assert.equal(handleWorkspaceLinkClick(event, () => { navigations += 1 }), false)
    assert.equal(event.prevented, 0, JSON.stringify(overrides))
  }
  assert.equal(navigations, 1)
  assert.equal(handleWorkspaceLinkClick(null, () => {}), false)
})

function createMemoryHistory(entries, cursor = entries.length - 1) {
  const stack = [...entries]
  let index = cursor
  return {
    get length() {
      return stack.length
    },
    get state() {
      return stack[index]
    },
    pushState(_state, _title, hash) {
      stack.splice(index + 1)
      stack.push(hash)
      index = stack.length - 1
    },
    back() {
      if (index > 0) index -= 1
      return stack[index]
    },
    forward() {
      if (index < stack.length - 1) index += 1
      return stack[index]
    },
  }
}

test('document tab history entries survive refresh, back, and forward', () => {
  const history = createMemoryHistory(['#documents'])
  assert.equal(
    pushWorkspaceLocation({
      history,
      hash: workspaceDocumentTabHash('entities'),
      currentHash: history.state,
    }),
    true,
  )
  assert.equal(history.state, '#documents?tab=entities')
  assert.equal(
    pushWorkspaceLocation({
      history,
      hash: workspaceDocumentTabHash('entities'),
      currentHash: history.state,
    }),
    false,
  )
  history.pushState(null, '', '#review')
  assert.equal(history.back(), '#documents?tab=entities')
  const restored = workspaceLocationFromHash(history.state)
  assert.equal(workspaceDocumentTabFromParams(restored.params, restored.route), 'entities')
  assert.equal(history.forward(), '#review')
  assert.equal(
    workspaceDocumentTabFromParams(
      workspaceLocationFromHash('#documents?tab=entities').params,
      'documents',
    ),
    'entities',
    'a refresh restores the tab from the URL',
  )
})

test('skip link focuses the main content landmark', () => {
  const main = createFocusElement('main')
  const root = {
    requested: [],
    getElementById(id) {
      this.requested.push(id)
      return id === WORKSPACE_MAIN_CONTENT_ID ? main : null
    },
  }
  assert.equal(WORKSPACE_MAIN_CONTENT_ID, 'main-content')
  assert.equal(focusWorkspaceMain(root), main)
  assert.equal(main.focused, 1)
  assert.deepEqual(root.requested, [WORKSPACE_MAIN_CONTENT_ID])
  assert.equal(focusWorkspaceMain({ getElementById: () => null }), null)
  assert.equal(focusWorkspaceMain(null), null)
})

test('document title follows the active navigation label', () => {
  assert.equal(workspaceDocumentTitle('文档与图谱'), `文档与图谱 · ${WORKSPACE_BASE_TITLE}`)
  assert.equal(workspaceDocumentTitle('  审核与评分  '), `审核与评分 · ${WORKSPACE_BASE_TITLE}`)
  assert.equal(workspaceDocumentTitle(''), WORKSPACE_BASE_TITLE)
  assert.equal(workspaceDocumentTitle(null), WORKSPACE_BASE_TITLE)
})
