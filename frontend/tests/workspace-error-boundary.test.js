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
    describeWorkspacePageError,
  } = await vite.ssrLoadModule('/src/WorkspaceErrorBoundary.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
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
    error: new Error('ScenarioInstanceFields 渲染失败'),
    onRetry: () => { retries += 1 },
    onHome: () => { homes += 1 },
  })
  const markup = renderToStaticMarkup(fallback)

  assert.match(markup, /role="alert"/)
  assert.match(markup, /页面内容无法显示/)
  assert.match(markup, /当前页面渲染失败，工作区导航仍可使用/)
  assert.match(markup, /页面渲染错误/)
  assert.match(markup, /ScenarioInstanceFields 渲染失败/)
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
  const logged = []
  const originalConsoleError = console.error
  console.error = (...args) => logged.push(args)
  try {
    boundary.state = WorkspacePageErrorBoundary.getDerivedStateFromError(failure)
    boundary.componentDidCatch(failure, { componentStack: ' at GeneratedContent' })
    const markup = renderToStaticMarkup(boundary.render())
    assert.match(markup, /role="alert"/)
    assert.match(markup, /generated content failed/)
    assert.match(markup, /重试当前页面/)
    assert.match(markup, /返回工作台/)
    assert.equal(logged.length, 1)
    assert.equal(logged[0][0], '工作区页面渲染失败')
    assert.equal(logged[0][1], failure)
    assert.match(logged[0][2], /GeneratedContent/)
  } finally {
    console.error = originalConsoleError
  }
  assert.equal(describeWorkspacePageError(new Error('  ')), '页面组件渲染失败，未提供错误详情。')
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
  assert.match(
    mainSource,
    /import \{ WorkspacePageContent, WorkspacePageErrorBoundary \} from '\.\/WorkspaceErrorBoundary\.jsx'/,
  )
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
  const renderPage = mainSource.slice(pageBodyStart, shellStart)
  assert.match(renderPage, /generation: renderGeneration/)
  assert.match(renderPage, /const renderCurrentPage = \(\) => \(pageBody\[page\] \?\? renderOverview\)\(\)/)
})

test('error boundary styles wrap recovery actions without clipping', () => {
  assert.match(stylesSource, /\.workspace-error-panel\s*\{[^}]*display:\s*grid/s)
  assert.match(stylesSource, /\.workspace-error-actions\s*\{[^}]*flex-wrap:\s*wrap/s)
})
