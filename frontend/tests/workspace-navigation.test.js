import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  WORKSPACE_PAGE_FALLBACK_SELECTOR,
  WORKSPACE_PAGE_TITLE_SELECTOR,
  createWorkspaceFocusRequest,
  focusWorkspacePage,
  navigateWorkspaceRoute,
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
  assert.match(
    mainSource,
    /import \{\n  createWorkspaceFocusRequest,\n  focusWorkspacePage,\n  navigateWorkspaceRoute,\n\} from '\.\/workspace-history\.js'/,
  )
  assert.match(mainSource, /<h1 data-workspace-page-title tabIndex=\{-1\}>\{title\}<\/h1>/)
  assert.match(mainSource, /<main className="main-area" tabIndex=\{-1\}>/)

  const routeEffect = sourceBetween(
    "if (authView !== 'workspace') return undefined\n    const handleHash",
    '}, [authView])',
  )
  assert.match(routeEffect, /const route = window\.location\.hash\.slice\(1\)/)
  assert.match(routeEffect, /if \(!isWorkspaceRoute\(route\) \|\| route === pageRef\.current\) return/)
  assert.match(routeEffect, /pageFocusRequest\.current\.request\(route\)/)
  assert.match(routeEffect, /window\.addEventListener\('hashchange', handleHash\)/)
  assert.match(routeEffect, /window\.addEventListener\('popstate', handleHash\)/)
  assert.match(routeEffect, /const initialRoute = workspaceRouteFromHash\(window\.location\.hash\)/)
  assert.match(routeEffect, /pageFocusRequest\.current\.request\(initialRoute\)/)
  assert.match(routeEffect, /window\.history\.replaceState\(null, '', `#\$\{initialRoute\}`\)/)
  assert.doesNotMatch(routeEffect, /pushState/)

  const focusEffect = sourceBetween(
    "  useEffect(() => {\n    if (authView !== 'workspace') {\n      pageFocusRequest.current.clear()",
    '}, [authView, page])',
  )
  assert.match(focusEffect, /if \(!pageFocusRequest\.current\.consume\(page\)\) return/)
  assert.match(focusEffect, /focusWorkspacePage\(\)/)
  assert.match(mainSource, /\}, \[authView, loginOpen, loginSaving, loginError\]\)/)

  const navigateBody = sourceBetween('  function navigate(route) {', '\n  }\n')
  assert.match(navigateBody, /navigateWorkspaceRoute\(\{/)
  assert.match(navigateBody, /history: window\.history/)
  assert.match(navigateBody, /currentRoute: pageRef\.current/)
  assert.match(navigateBody, /nextRoute: route/)
  assert.match(navigateBody, /isRouteValid: isWorkspaceRoute/)
  assert.match(navigateBody, /if \(!navigated\) return/)
  assert.match(navigateBody, /pageFocusRequest\.current\.request\(route\)/)
  assert.match(navigateBody, /setPage\(route\)/)
  assert.doesNotMatch(navigateBody, /replaceState/)
})
