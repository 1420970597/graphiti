import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  createHookHarness,
  findElement,
  textOf,
} from './helpers/hook-harness.js'

let vite
let DocumentDetailView
let PageRegionControls
let parsePageRegionInputs
let usePageImagePreview

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'page-region-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ PageRegionControls, parsePageRegionInputs } = await vite.ssrLoadModule(
    '/src/PageRegionControls.jsx',
  ))
  ;({ usePageImagePreview } = await vite.ssrLoadModule('/src/usePageImagePreview.js'))
  ;({ DocumentDetailView } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const VALID_INPUT = { left: '0.1', top: '0.2', right: '0.8', bottom: '0.9' }

test('parses a complete normalized rectangle', () => {
  assert.deepEqual(parsePageRegionInputs(VALID_INPUT), {
    region: [0.1, 0.2, 0.8, 0.9],
  })
  assert.deepEqual(
    parsePageRegionInputs({ left: '0', top: '0', right: '1', bottom: '1' }),
    { region: [0, 0, 1, 1] },
  )
  assert.deepEqual(
    parsePageRegionInputs({ left: ' 0 ', top: '.5', right: '1e0', bottom: '0.75' }),
    { region: [0, 0.5, 1, 0.75] },
  )
})

test('rejects incomplete, non-finite, reversed, empty and out-of-range input', () => {
  const invalid = [
    { ...VALID_INPUT, left: '' },
    { ...VALID_INPUT, bottom: '   ' },
    { ...VALID_INPUT, left: 'nan' },
    { ...VALID_INPUT, top: 'Infinity' },
    { ...VALID_INPUT, left: 'abc' },
    { ...VALID_INPUT, left: '0x1' },
    { ...VALID_INPUT, left: '0.8', right: '0.2' },
    { ...VALID_INPUT, top: '0.9', bottom: '0.2' },
    { ...VALID_INPUT, left: '0.5', right: '0.5' },
    { ...VALID_INPUT, top: '0.5', bottom: '0.5' },
    { ...VALID_INPUT, left: '-0.1' },
    { ...VALID_INPUT, right: '1.1' },
  ]
  for (const values of invalid) {
    assert.ok(parsePageRegionInputs(values).error, JSON.stringify(values))
    assert.equal(parsePageRegionInputs(values).region, undefined)
  }
})

test('renders four labeled inputs, a submit apply and a reset control', () => {
  const html = renderToStaticMarkup(React.createElement(PageRegionControls, {
    onApply() {},
    onReset() {},
  }))

  assert.match(html, /aria-label="PDF 页面区域裁剪"/)
  assert.equal((html.match(/<input\b/g) ?? []).length, 4)
  for (const label of ['左边界', '上边界', '右边界', '下边界']) {
    assert.match(html, new RegExp(`>${label}</label>`))
  }
  assert.match(html, /type="submit"[^>]*>应用区域</)
  assert.match(html, /type="button"[^>]*>重置为整页</)
  assert.match(html, /当前显示整页/)
  assert.match(html, /左上角原点/)
})

function inputFor(harness, key) {
  return findElement(harness.tree, (element) => element.props?.id?.endsWith(`-${key}`))
}

function submitForm(harness) {
  const form = findElement(harness.tree, (element) => element.type === 'form')
  form.props.onSubmit({ preventDefault() {} })
}

test('applies only a valid rectangle and resets the inputs', () => {
  const applied = []
  let resets = 0
  const harness = createHookHarness(PageRegionControls, {
    onApply: (region) => applied.push(region),
    onReset: () => { resets += 1 },
  })

  for (const [key, value] of Object.entries(VALID_INPUT)) {
    inputFor(harness, key).props.onChange({ target: { value } })
  }
  submitForm(harness)

  assert.deepEqual(applied, [[0.1, 0.2, 0.8, 0.9]])
  assert.equal(findElement(harness.tree, (element) => element.props?.role === 'alert'), null)

  const reset = findElement(harness.tree, (element) => element.props?.children === '重置为整页')
  reset.props.onClick()
  assert.equal(resets, 1)
  for (const key of Object.keys(VALID_INPUT)) {
    assert.equal(inputFor(harness, key).props.value, '')
  }
})

test('shows a fixed error and does not apply an invalid rectangle', () => {
  const applied = []
  const harness = createHookHarness(PageRegionControls, {
    onApply: (region) => applied.push(region),
    onReset() {},
  })
  inputFor(harness, 'left').props.onChange({ target: { value: '0.5' } })
  inputFor(harness, 'top').props.onChange({ target: { value: '0' } })
  inputFor(harness, 'right').props.onChange({ target: { value: '0.5' } })
  inputFor(harness, 'bottom').props.onChange({ target: { value: '1' } })

  submitForm(harness)

  assert.deepEqual(applied, [])
  const alert = findElement(harness.tree, (element) => element.props?.role === 'alert')
  assert.equal(textOf(alert), '区域必须满足左边界 < 右边界且上边界 < 下边界。')
})

function detailDocument() {
  const page = (pageNumber) => ({
    page_number: pageNumber,
    text: `Synthetic page ${pageNumber}.`,
    ocr_status: 'not_required',
    image_status: 'not_applicable',
    ocr_confidence: null,
    enrichment_model_id: '',
    image_description: '',
    layout_regions: [],
    layout_items: [],
  })
  return {
    document_id: 'document-pdf',
    corpus_id: 'corpus-1',
    group_id: 'group-1',
    source_format: 'pdf',
    source_url: 'https://example.test/source',
    authorization_note: 'internal use',
    usage_note: 'training',
    file_sha256: 'a'.repeat(64),
    author: 'Synthetic Author',
    parser_version: 'parser-1',
    page_count: 2,
    status: 'parsed',
    ingest_status: 'not_started',
    chunking_strategy_version: 'recursive-boundaries-v2',
    chunk_min_characters: 100,
    chunk_max_characters: 1000,
    chunk_overlap_characters: 50,
    chunks: [],
    pages: [page(1), page(2)],
    source_blocks: [],
    integrity_report: {
      declared_page_count: 2,
      parsed_page_count: 2,
      structure_complete: true,
      declared_page_count_verified: true,
      missing_pages: [],
      duplicate_text_pages: [],
      empty_text_pages: [],
      unresolved_visual_pages: [],
      visual_pages: [],
    },
  }
}

function detailProps(overrides = {}) {
  return {
    document: detailDocument(),
    loading: false,
    pageOffset: 0,
    onPageOffsetChange: () => {},
    selectedPageNumber: 1,
    onSelectedPageChange: () => {},
    onRefresh: () => {},
    enrichmentJobs: [],
    onCancelJob: () => {},
    onEnrichPages: async () => null,
    onLoadPageImage: async () => ({ blob: 'page' }),
    canWrite: false,
    canManageExportPolicy: false,
    onExportPolicySaved: () => {},
    ...overrides,
  }
}

test('document detail PDF source view renders the region entry point', () => {
  const html = renderToStaticMarkup(React.createElement(
    DocumentDetailView,
    detailProps(),
  ))

  assert.match(html, /原始页面预览/)
  assert.match(html, /aria-label="PDF 页面区域裁剪"/)
  assert.match(html, /应用区域/)
  assert.match(html, /重置为整页/)
})

test('an applied region stays with its original document at the same page number', () => {
  const props = detailProps({ onLoadPageImage: () => new Promise(() => {}) })
  const harness = createHookHarness(DocumentDetailView, props, { runEffects: false })
  const controls = () => findElement(harness.tree, (element) => element.type === PageRegionControls)
  const region = [0.1, 0.2, 0.8, 0.9]
  controls().props.onApply(region)
  assert.deepEqual(controls().props.appliedRegion, region)
  harness.update({ ...props, document: { ...props.document, document_id: 'other-pdf' } })
  assert.equal(controls().props.appliedRegion, null)
  harness.unmount()
})

function PageImagePreviewProbe(props) {
  const state = usePageImagePreview(props)
  return React.createElement('output', { 'data-state': JSON.stringify(state) })
}

test('a previous preview is hidden before effects run for a different document', async (t) => {
  const previousURL = globalThis.URL
  const revoked = []
  globalThis.URL = {
    createObjectURL: () => 'blob:first-document',
    revokeObjectURL: (url) => revoked.push(url),
  }
  t.after(() => { globalThis.URL = previousURL })
  const props = {
    documentId: 'document-pdf',
    pageNumber: 1,
    loadPageImage: async () => ({ blob: 'first-page' }),
  }
  const harness = createHookHarness(PageImagePreviewProbe, props, { runEffects: false })
  const preview = () => JSON.parse(harness.tree.props['data-state'])
  harness.flushEffects()
  await Promise.resolve()
  assert.equal(preview().url, 'blob:first-document')

  harness.update({ ...props, documentId: 'other-pdf' })
  assert.deepEqual(preview(), { url: '', loading: true, error: '' })
  harness.flushEffects()
  assert.deepEqual(revoked, ['blob:first-document'])
  harness.unmount()
})

test('page image preview ignores stale responses after the page or region changes', async () => {
  const pending = []
  const calls = []
  const loadPageImage = (documentId, pageNumber, options) => {
    calls.push({ documentId, pageNumber, options })
    return new Promise((resolve) => pending.push(resolve))
  }
  const created = []
  const revoked = []
  const previousURL = globalThis.URL
  globalThis.URL = {
    createObjectURL(blob) {
      const url = `blob:${blob}`
      created.push(url)
      return url
    },
    revokeObjectURL(url) {
      revoked.push(url)
    },
  }
  try {
    const harness = createHookHarness(PageImagePreviewProbe, {
      documentId: 'document-pdf',
      pageNumber: 1,
      region: null,
      loadPageImage,
    })
    assert.equal(calls.length, 1)
    assert.equal(calls[0].pageNumber, 1)
    assert.equal(calls[0].options, undefined)

    harness.update({ documentId: 'document-pdf', pageNumber: 2, region: null, loadPageImage })
    assert.equal(calls.length, 2)
    assert.equal(calls[1].pageNumber, 2)

    harness.update({
      documentId: 'document-pdf',
      pageNumber: 2,
      region: [0.1, 0.2, 0.8, 0.9],
      loadPageImage,
    })
    assert.equal(calls.length, 3)
    assert.deepEqual(calls[2].options, { region: [0.1, 0.2, 0.8, 0.9] })

    // Resolve newest first, then the abandoned page-2 and page-1 requests.
    pending[2]({ blob: 'region' })
    await Promise.resolve()
    pending[1]({ blob: 'page-2' })
    await Promise.resolve()
    pending[0]({ blob: 'page-1' })
    await Promise.resolve()
    await Promise.resolve()

    const output = findElement(harness.tree, (element) => element.type === 'output')
    const state = JSON.parse(output.props['data-state'])
    assert.equal(state.url, 'blob:region')
    assert.equal(state.loading, false)
    assert.equal(state.error, '')
    assert.equal(created.filter((url) => url === 'blob:region').length, 1)
    assert.deepEqual(revoked.sort(), ['blob:page-1', 'blob:page-2'])
    harness.unmount()
  } finally {
    globalThis.URL = previousURL
  }
})

test('document detail integrity report lists failed PDF pages', () => {
  const document = detailDocument()
  document.integrity_report = {
    ...document.integrity_report,
    algorithm_version: '3',
    failed_pages: [2],
    empty_text_pages: [2],
  }
  const html = renderToStaticMarkup(React.createElement(
    DocumentDetailView,
    detailProps({ document }),
  ))
  const text = html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
  assert.match(text, /需要检查/)
  assert.match(text, /解析失败页 2/)
})
