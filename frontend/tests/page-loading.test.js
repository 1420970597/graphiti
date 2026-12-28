import assert from 'node:assert/strict'
import test from 'node:test'
import { createLazyPageLoader, resolveLazyPageView } from '../src/page-loading.js'

test('loads a page module once and reuses the cached renderer', async () => {
  let calls = 0
  const loader = createLazyPageLoader({
    documents: async () => {
      calls += 1
      return { default: () => 'documents' }
    },
  })

  assert.equal(loader.has('documents'), true)
  assert.equal(loader.has('settings'), false)
  assert.equal(loader.peek('documents'), null)

  const [first, second] = await Promise.all([
    loader.load('documents'),
    loader.load('documents'),
  ])

  assert.equal(first, second)
  assert.equal(calls, 1)
  assert.equal(loader.peek('documents'), first)
  assert.equal(await loader.load('documents'), first)
  assert.equal(calls, 1)
})

test('an unknown route resolves null without requesting a module', async () => {
  let calls = 0
  const loader = createLazyPageLoader({
    documents: async () => {
      calls += 1
      return { default: () => null }
    },
  })

  assert.equal(await loader.load('settings'), null)
  assert.equal(loader.peek('settings'), null)
  assert.equal(calls, 0)
})

test('a failed page load is evicted so the retry control can load it again', async () => {
  let calls = 0
  const loader = createLazyPageLoader({
    exports: async () => {
      calls += 1
      if (calls === 1) throw new Error('offline')
      return { default: () => 'exports' }
    },
  })

  await assert.rejects(loader.load('exports'), /offline/)
  assert.equal(loader.peek('exports'), null)

  const page = await loader.load('exports')
  assert.equal(typeof page, 'function')
  assert.equal(page(), 'exports')
  assert.equal(calls, 2)
})

test('a page module without a default renderer is rejected and not cached', async () => {
  let calls = 0
  const loader = createLazyPageLoader({
    generation: async () => {
      calls += 1
      return calls === 1 ? {} : { default: () => 'generation' }
    },
  })

  await assert.rejects(loader.load('generation'), /缺少默认组件/)
  assert.equal(loader.peek('generation'), null)
  assert.equal((await loader.load('generation'))(), 'generation')
})

test('the page view prefers a cached renderer over in-flight route state', () => {
  const cachedComponent = () => 'cached'
  const view = resolveLazyPageView({
    page: 'documents',
    hasRoute: true,
    cachedComponent,
    state: { route: 'documents', Component: null, error: '' },
  })

  assert.deepEqual(view, { kind: 'ready', Component: cachedComponent })
})

test('the page view only shows an error that belongs to the current route', () => {
  assert.deepEqual(
    resolveLazyPageView({
      page: 'generation',
      hasRoute: true,
      state: { route: 'generation', Component: null, error: '页面资源加载失败' },
    }),
    { kind: 'error', error: '页面资源加载失败' },
  )

  assert.deepEqual(
    resolveLazyPageView({
      page: 'exports',
      hasRoute: true,
      state: { route: 'generation', Component: null, error: '页面资源加载失败' },
    }),
    { kind: 'loading' },
  )
})

test('the page view is eager for routes without a lazy module', () => {
  assert.deepEqual(
    resolveLazyPageView({ page: 'overview', hasRoute: false }),
    { kind: 'eager' },
  )
  assert.deepEqual(
    resolveLazyPageView({ page: 'documents', hasRoute: true, state: {} }),
    { kind: 'loading' },
  )
})
