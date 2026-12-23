// Route-level page loading: each lazily imported page module is requested at
// most once per session, concurrent requests share one promise, and a failed
// request is evicted so the page-level retry control can try again.
export function createLazyPageLoader(loaders = {}) {
  const cache = new Map()

  function has(route) {
    return Object.hasOwn(loaders, route)
  }

  function peek(route) {
    return cache.get(route)?.Component ?? null
  }

  function load(route) {
    if (!has(route)) return Promise.resolve(null)
    const cached = cache.get(route)
    if (cached?.Component) return Promise.resolve(cached.Component)
    if (cached?.promise) return cached.promise
    const promise = Promise.resolve()
      .then(() => loaders[route]())
      .then((module) => {
        const Component = module?.default
        if (typeof Component !== 'function') {
          throw new Error(`页面模块缺少默认组件：${route}`)
        }
        cache.set(route, { Component })
        return Component
      })
      .catch((error) => {
        cache.delete(route)
        throw error
      })
    cache.set(route, { promise })
    return promise
  }

  return { has, peek, load }
}

// Collapse the loader cache and the in-flight request state into one view.
// A page only shows an error when it belongs to the current route, so a late
// failure from a previously opened page cannot replace the active page.
export function resolveLazyPageView({ page, hasRoute, cachedComponent = null, state = {} }) {
  if (!hasRoute) return { kind: 'eager' }
  const Component = cachedComponent
    ?? (state.route === page ? state.Component : null)
  if (Component) return { kind: 'ready', Component }
  if (state.route === page && state.error) return { kind: 'error', error: state.error }
  return { kind: 'loading' }
}
