export const WORKSPACE_PAGE_TITLE_SELECTOR = '[data-workspace-page-title]'
export const WORKSPACE_PAGE_FALLBACK_SELECTOR = '.main-area'
export const WORKSPACE_MAIN_CONTENT_ID = 'main-content'
export const WORKSPACE_BASE_TITLE = 'Graphiti 数据制备工作台'
export const WORKSPACE_DOCUMENT_TAB_PARAM = 'tab'
export const WORKSPACE_DOCUMENT_TABS = ['documents', 'entities', 'profile']
export const DEFAULT_WORKSPACE_DOCUMENT_TAB = 'documents'

export function workspaceRouteHash(route, params = null) {
  const search = params instanceof URLSearchParams
    ? params.toString()
    : new URLSearchParams(params ?? {}).toString()
  return search ? `#${route}?${search}` : `#${route}`
}

export function workspaceLocationFromHash(hash = '') {
  const raw = String(hash ?? '').replace(/^#/, '')
  const queryIndex = raw.indexOf('?')
  const route = queryIndex === -1 ? raw : raw.slice(0, queryIndex)
  const params = new URLSearchParams(queryIndex === -1 ? '' : raw.slice(queryIndex + 1))
  return { route, params }
}

// Only a fixed, non-sensitive tab name is ever persisted. Search text, scope
// ids, tokens and document content stay in memory.
export function workspaceDocumentTabFromParams(params, route) {
  if (route !== 'documents') return DEFAULT_WORKSPACE_DOCUMENT_TAB
  const tab = params && typeof params.get === 'function'
    ? params.get(WORKSPACE_DOCUMENT_TAB_PARAM)
    : ''
  return WORKSPACE_DOCUMENT_TABS.includes(tab) ? tab : DEFAULT_WORKSPACE_DOCUMENT_TAB
}

export function workspaceDocumentTabParams(tab) {
  return tab && tab !== DEFAULT_WORKSPACE_DOCUMENT_TAB
    ? { [WORKSPACE_DOCUMENT_TAB_PARAM]: tab }
    : null
}

export function workspaceDocumentTabHash(tab) {
  return workspaceRouteHash('documents', workspaceDocumentTabParams(tab))
}

export function workspaceDocumentTitle(pageLabel = '') {
  const label = typeof pageLabel === 'string' ? pageLabel.trim() : ''
  return label ? `${label} · ${WORKSPACE_BASE_TITLE}` : WORKSPACE_BASE_TITLE
}

export function navigateWorkspaceRoute({
  history,
  currentRoute,
  nextRoute,
  isRouteValid,
}) {
  if (typeof isRouteValid !== 'function' || !isRouteValid(nextRoute)) return false
  if (nextRoute === currentRoute) return false
  history.pushState(null, '', workspaceRouteHash(nextRoute))
  return true
}

export function pushWorkspaceLocation({ history, hash, currentHash = '' }) {
  if (!history || typeof history.pushState !== 'function') return false
  const nextHash = String(hash ?? '')
  if (!nextHash || nextHash === String(currentHash ?? '')) return false
  history.pushState(null, '', nextHash)
  return true
}

// A plain primary click is the only activation the workspace router takes
// over. Modified clicks (new tab/window), middle clicks and already-handled
// events keep their browser-native behavior on the real href.
export function isPlainWorkspaceLinkEvent(event) {
  if (!event || event.defaultPrevented) return false
  if (typeof event.button === 'number' && event.button !== 0) return false
  return !(event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
}

export function handleWorkspaceLinkClick(event, navigate) {
  if (!isPlainWorkspaceLinkEvent(event)) return false
  event.preventDefault()
  if (typeof navigate === 'function') navigate()
  return true
}

export function createWorkspaceFocusRequest() {
  let pendingRoute = null
  return {
    request(route) {
      pendingRoute = typeof route === 'string' && route ? route : null
    },
    clear() {
      pendingRoute = null
    },
    consume(committedRoute) {
      if (pendingRoute === null || pendingRoute !== committedRoute) return false
      pendingRoute = null
      return true
    },
  }
}

export function focusWorkspacePage(root = globalThis.document) {
  if (!root || typeof root.querySelector !== 'function') return null
  const target = root.querySelector(WORKSPACE_PAGE_TITLE_SELECTOR)
    ?? root.querySelector(WORKSPACE_PAGE_FALLBACK_SELECTOR)
  if (!target || typeof target.focus !== 'function') return null
  target.focus()
  return target
}

export function focusWorkspaceMain(root = globalThis.document) {
  if (!root || typeof root.getElementById !== 'function') return null
  const target = root.getElementById(WORKSPACE_MAIN_CONTENT_ID)
  if (!target || typeof target.focus !== 'function') return null
  target.focus()
  return target
}
