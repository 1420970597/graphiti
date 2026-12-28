// Minimal hook dispatcher for rendering exported React components in a
// Node-only test process. It implements only the hooks the components under
// test use, and can defer effects so UI wiring can be exercised without a
// browser or a live backend.
import React from 'react'

export function createHookHarness(Component, initialProps, { runEffects = true } = {}) {
  const internals = React.__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE
  const slots = []
  let cursor = 0
  let currentProps = initialProps
  let mounted = true
  let tree = null
  let renderCount = 0
  let pendingEffects = []
  let unmountedUpdates = 0

  const depsChanged = (slot, deps) => !slot.initialized
    || !deps
    || !slot.deps
    || deps.length !== slot.deps.length
    || deps.some((value, index) => !Object.is(value, slot.deps[index]))

  const dispatcher = {
    useState(initial) {
      const index = cursor++
      if (!(index in slots)) {
        slots[index] = { kind: 'state', value: typeof initial === 'function' ? initial() : initial }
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
    useMemo(factory, deps) {
      const index = cursor++
      const slot = slots[index]
      if (!slot || slot.kind !== 'memo' || depsChanged(slot, deps)) {
        slots[index] = { kind: 'memo', value: factory(), deps, initialized: true }
      }
      return slots[index].value
    },
    useCallback(callback, deps) {
      const index = cursor++
      const slot = slots[index]
      if (!slot || slot.kind !== 'callback' || depsChanged(slot, deps)) {
        slots[index] = { kind: 'callback', value: callback, deps, initialized: true }
      }
      return slots[index].value
    },
    useEffect(effect, deps) {
      const index = cursor++
      if (!(index in slots)) {
        slots[index] = { kind: 'effect', initialized: false, deps: null, cleanup: null }
      }
      const slot = slots[index]
      if (depsChanged(slot, deps)) pendingEffects.push({ slot, effect, deps })
    },
    useLayoutEffect(effect, deps) {
      dispatcher.useEffect(effect, deps)
    },
  }

  function flushEffects() {
    const pending = pendingEffects
    pendingEffects = []
    for (const item of pending) {
      item.slot.cleanup?.()
      item.slot.cleanup = null
      item.slot.deps = item.deps
      item.slot.initialized = true
      const cleanup = item.effect()
      item.slot.cleanup = typeof cleanup === 'function' ? cleanup : null
    }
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
    if (runEffects) flushEffects()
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
    flushEffects,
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

export function walkElements(node, visit, seen = new Set()) {
  if (Array.isArray(node)) {
    for (const child of node) walkElements(child, visit, seen)
    return
  }
  if (!React.isValidElement(node) || seen.has(node)) return
  seen.add(node)
  visit(node)
  for (const value of Object.values(node.props ?? {})) {
    if (React.isValidElement(value) || Array.isArray(value)) walkElements(value, visit, seen)
  }
}

export function findElement(node, predicate) {
  let found = null
  walkElements(node, (element) => {
    if (!found && predicate(element)) found = element
  })
  return found
}

export function findAllElements(node, predicate) {
  const found = []
  walkElements(node, (element) => {
    if (predicate(element)) found.push(element)
  })
  return found
}

export function textOf(node) {
  if (Array.isArray(node)) return node.map(textOf).join('')
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (!React.isValidElement(node)) return ''
  return textOf(node.props.children)
}
