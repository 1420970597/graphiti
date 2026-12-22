export const WORKSPACE_PAGE_TITLE_SELECTOR = '[data-workspace-page-title]'
export const WORKSPACE_PAGE_FALLBACK_SELECTOR = '.main-area'

export function workspaceRouteHash(route) {
  return `#${route}`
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
