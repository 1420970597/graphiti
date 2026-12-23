import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let WorkspacePageContent
let WorkspacePageErrorBoundary
let WorkspacePageErrorFallback
let WorkspaceRootErrorBoundary
let WorkspaceRootErrorFallback
let describeWorkspacePageError

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    WorkspacePageContent,
    WorkspacePageErrorBoundary,
    WorkspacePageErrorFallback,
    WorkspaceRootErrorBoundary,
    WorkspaceRootErrorFallback,
    describeWorkspacePageError,
  } = await vite.ssrLoadModule('/src/WorkspaceErrorBoundary.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = workspaceSource
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

function findButtonWithLabel(element, label) {
  if (Array.isArray(element)) {
    for (const child of element) {
      const found = findButtonWithLabel(child, label)
      if (found) return found
    }
    return null
  }
  if (!element || typeof element !== 'object') return null
  if (element.props?.children === label && typeof element.props.onClick === 'function') return element
  return findButtonWithLabel(element.props?.children, label)
}

test('fallback keeps navigation context and exposes retry and home recovery actions', () => {
  let retries = 0
  let homes = 0
  const fallback = WorkspacePageErrorFallback({
    onRetry: () => { retries += 1 },
    onHome: () => { homes += 1 },
  })
  const markup = renderToStaticMarkup(fallback)

  assert.match(markup, /role="alert"/)
  assert.match(markup, /页面内容无法显示/)
  assert.match(markup, /当前页面渲染失败，工作区导航仍可使用/)
  assert.match(markup, /页面渲染错误/)
  assert.match(markup, /页面渲染遇到意外错误/)
  assert.match(markup, /重试当前页面/)
  assert.match(markup, /返回工作台/)

  findButtonWithLabel(fallback, '重试当前页面').props.onClick()
  findButtonWithLabel(fallback, '返回工作台').props.onClick()
  assert.equal(retries, 1)
  assert.equal(homes, 1)
})

test('error boundary catches render errors, logs component context, and keeps the fallback actionable', () => {
  const boundary = new WorkspacePageErrorBoundary({
    onHome: () => {},
    children: React.createElement('span', null, 'child content'),
  })
  assert.equal(renderToStaticMarkup(boundary.render()), '<span>child content</span>')

  const failure = new Error('generated content failed')
  failure.name = 'SyntheticAlnumErrorName'
  const logged = []
  const originalConsoleError = console.error
  console.error = (...args) => logged.push(args)
  try {
    boundary.state = WorkspacePageErrorBoundary.getDerivedStateFromError(failure)
    boundary.componentDidCatch(failure, { componentStack: ' at GeneratedContent' })
    const markup = renderToStaticMarkup(boundary.render())
    assert.match(markup, /role="alert"/)
    assert.doesNotMatch(markup, /generated content failed/)
    assert.doesNotMatch(markup, /SyntheticAlnumErrorName/)
    assert.match(markup, /页面渲染遇到意外错误/)
    assert.match(markup, /重试当前页面/)
    assert.match(markup, /返回工作台/)
    assert.equal(logged.length, 1)
    assert.equal(logged[0][0], '工作区页面渲染失败')
    assert.equal(logged[0][1], failure)
    assert.match(logged[0][2], /GeneratedContent/)
  } finally {
    console.error = originalConsoleError
  }
})

test('a falsy thrown value is still caught instead of rendering the failed child again', () => {
  for (const thrown of [null, undefined, 0, '', false]) {
    const boundary = new WorkspacePageErrorBoundary({
      children: React.createElement('span', null, 'child content'),
    })
    boundary.state = WorkspacePageErrorBoundary.getDerivedStateFromError(thrown)
    const markup = renderToStaticMarkup(boundary.render())
    assert.match(markup, /role="alert"/, `thrown value ${String(thrown)} must show the fallback`)
    assert.match(markup, /页面渲染遇到意外错误/)
    assert.doesNotMatch(markup, /child content/)
  }
  assert.match(describeWorkspacePageError(), /页面渲染遇到意外错误/)
  assert.doesNotMatch(describeWorkspacePageError({ name: 'SyntheticAlnumErrorName' }), /SyntheticAlnumErrorName/)
  assert.doesNotMatch(describeWorkspacePageError(new Error('secret-message')), /secret-message/)
})

test('root fallback offers retry, home, and sign-out without leaking the raw exception', () => {
  let retries = 0
  let homes = 0
  let logouts = 0
  const fallback = WorkspaceRootErrorFallback({
    onRetry: () => { retries += 1 },
    onHome: () => { homes += 1 },
    onLogout: () => { logouts += 1 },
  })
  const markup = renderToStaticMarkup(fallback)

  assert.match(markup, /role="alert"/)
  assert.match(markup, /工作区无法加载/)
  assert.match(markup, /界面渲染错误/)
  assert.match(markup, /页面渲染遇到意外错误/)
  assert.doesNotMatch(markup, /token=secret-value/)
  assert.match(markup, /重试加载/)
  assert.match(markup, /返回工作台/)
  assert.match(markup, /退出登录/)

  findButtonWithLabel(fallback, '重试加载').props.onClick()
  findButtonWithLabel(fallback, '返回工作台').props.onClick()
  findButtonWithLabel(fallback, '退出登录').props.onClick()
  assert.equal(retries, 1)
  assert.equal(homes, 1)
  assert.equal(logouts, 1)
})

test('root boundary catches shell failures and recovers through retry, home, and sign-out', () => {
  let homes = 0
  let logouts = 0
  let invalidations = 0
  const boundary = new WorkspaceRootErrorBoundary({
    onHome: () => { homes += 1 },
    onLogout: () => { logouts += 1 },
    onSessionInvalidate: () => { invalidations += 1 },
    children: React.createElement('span', null, 'shell content'),
  })
  assert.equal(renderToStaticMarkup(boundary.render()), '<span>shell content</span>')

  const failure = new Error('shell failed')
  const logged = []
  const originalConsoleError = console.error
  console.error = (...args) => logged.push(args)
  try {
    boundary.state = WorkspaceRootErrorBoundary.getDerivedStateFromError(failure)
    boundary.componentDidCatch(failure, { componentStack: ' at AppContent' })
    const fallback = boundary.render()
    const markup = renderToStaticMarkup(fallback)
    assert.match(markup, /工作区无法加载/)
    assert.equal(logged.length, 1)
    assert.equal(logged[0][0], '工作区渲染失败')
    assert.equal(logged[0][1], failure)
    assert.match(logged[0][2], /AppContent/)
    assert.equal(invalidations, 1)

    // An unmounted boundary cannot commit state in a unit test, but every
    // recovery action must be wired to the fallback controls.
    assert.equal(fallback.props.onRetry, boundary.retry)
    assert.equal(fallback.props.onHome, boundary.home)
    assert.equal(fallback.props.onLogout, boundary.logout)

    boundary.home()
    assert.equal(homes, 1)

    boundary.logout()
    assert.equal(logouts, 1)
  } finally {
    console.error = originalConsoleError
  }

  for (const thrown of [null, undefined, 0, false]) {
    const falsyBoundary = new WorkspaceRootErrorBoundary({ children: 'child' })
    falsyBoundary.state = WorkspaceRootErrorBoundary.getDerivedStateFromError(thrown)
    assert.match(renderToStaticMarkup(falsyBoundary.render()), /工作区无法加载/)
  }
})

test('workspace page content renders lazily so child crashes are caught by the boundary', () => {
  assert.equal(
    renderToStaticMarkup(React.createElement(WorkspacePageContent, {
      renderPage: () => React.createElement('p', null, 'page body'),
    })),
    '<p>page body</p>',
  )
})

test('workspace shell keeps navigation outside the page error boundary and resets it per route', () => {
  assert.match(mainSource, /WorkspacePageContent/)
  assert.match(mainSource, /WorkspacePageErrorBoundary/)
  assert.match(mainSource, /WorkspaceRootErrorBoundary/)
  assert.match(mainSource, /from '\.\/WorkspaceErrorBoundary\.jsx'/)
  const shellStart = mainSource.indexOf('<div className="app-shell">')
  const shellEnd = mainSource.indexOf('function Field(', shellStart)
  assert.notEqual(shellStart, -1)
  assert.notEqual(shellEnd, -1)
  const shell = mainSource.slice(shellStart, shellEnd)

  assert.match(shell, /<aside className="sidebar">/)
  assert.match(shell, /<nav className="primary-nav" aria-label="主导航">/)
  assert.match(
    shell,
    /<div className="page-content">\s*<WorkspacePageErrorBoundary key=\{page\} onHome=\{\(\) => navigate\('overview'\)\}>/,
  )
  assert.match(shell, /<WorkspacePageContent renderPage=\{renderCurrentPage\} \/>/)
  assert.match(shell, /<\/WorkspacePageErrorBoundary>\s*<\/div>/)
  assert.ok(shell.indexOf('<nav className="primary-nav"') < shell.indexOf('<WorkspacePageErrorBoundary'))
  assert.ok(shell.indexOf('<WorkspacePageErrorBoundary') > shell.indexOf('<div className="page-content">'))

  const pageBodyStart = mainSource.indexOf('const pageBody = {')
  assert.notEqual(pageBodyStart, -1)
  assert.match(mainSource, /generation: \(\) => import\('\.\/pages\/generation-page\.jsx'\)/)
  const renderPage = mainSource.slice(pageBodyStart, shellStart)
  assert.match(renderPage, /const renderCurrentPage = \(\) => \{/)
  assert.match(renderPage, /if \(!lazyPageRequested\) return \(pageBody\[page\] \?\? renderOverview\)\(\)/)
  assert.match(renderPage, /return lazyPageView\.Component\(lazyPageApis\[page\]\)/)
})

test('root boundary wraps the workspace shell and keeps session recovery inside the app', () => {
  assert.match(mainSource, /function App\(\) \{\s*const sessionEpoch = React\.useRef\(0\)/)
  assert.match(
    mainSource,
    /<WorkspaceRootErrorBoundary\s*onHome=\{\(\) => \{ window\.location\.hash = '#overview' \}\}\s*onLogout=\{rootLogout\}\s*onSessionInvalidate=\{invalidateSession\}\s*>\s*<AppContent sessionEpoch=\{sessionEpoch\} \/>\s*<\/WorkspaceRootErrorBoundary>/,
  )
  assert.match(mainSource, /createRoot\(document\.getElementById\('app'\)\)\.render\(<App \/>\)/)
})

test('error boundary styles wrap recovery actions without clipping', () => {
  assert.match(stylesSource, /\.workspace-error-panel\s*\{[^}]*display:\s*grid/s)
  assert.match(stylesSource, /\.workspace-error-actions\s*\{[^}]*flex-wrap:\s*wrap/s)
  assert.match(stylesSource, /\.workspace-root-error\s+\.workspace-error-panel\s*\{[^}]*width:/s)
})
