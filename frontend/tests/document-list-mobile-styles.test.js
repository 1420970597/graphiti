import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')
const documentNameSelector = '.ops-table:has(.document-name)'
const documentHeadSelector = `${documentNameSelector} .openui-table-head:first-child`
const documentCellSelector = `${documentNameSelector} .openui-table-cell:first-child`

let vite
let DocumentListRow

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'document-list-mobile-styles-test-entrypoint',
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
  ;({ DocumentListRow } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function normalizeSelector(value) {
  return value.trim().replace(/\s+/g, ' ')
}

function mediaBlock(query) {
  const marker = `@media ${query} {`
  const start = stylesSource.indexOf(marker)
  assert.notEqual(start, -1, `missing ${marker}`)
  let depth = 0
  for (let index = start; index < stylesSource.length; index += 1) {
    if (stylesSource[index] === '{') depth += 1
    if (stylesSource[index] === '}') {
      depth -= 1
      if (depth === 0) return stylesSource.slice(start, index + 1)
    }
  }
  throw new Error(`unterminated ${marker}`)
}

function ruleBody(css, selector) {
  const target = normalizeSelector(selector)
  const bodies = []
  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectors = match[1].split(',').map(normalizeSelector)
    if (selectors.includes(target)) bodies.push(match[2])
  }
  return bodies.join(' ')
}

function declarationValue(body, property) {
  const match = body.match(new RegExp(`(?:^|[;\\s])${property}:\\s*([^;]+);`))
  assert.ok(match, `missing ${property} declaration`)
  return match[1].trim()
}

function splitArguments(value) {
  const args = []
  let depth = 0
  let start = 0
  for (let index = 0; index < value.length; index += 1) {
    if (value[index] === '(') depth += 1
    if (value[index] === ')') depth -= 1
    if (value[index] === ',' && depth === 0) {
      args.push(value.slice(start, index).trim())
      start = index + 1
    }
  }
  args.push(value.slice(start).trim())
  return args
}

function evaluateLength(expression, viewportWidth) {
  const value = expression.trim()
  const pixel = value.match(/^(\d+(?:\.\d+)?)px$/)
  if (pixel) return Number(pixel[1])
  const viewport = value.match(/^(\d+(?:\.\d+)?)vw$/)
  if (viewport) return (Number(viewport[1]) * viewportWidth) / 100
  const mathFunction = value.match(/^(min|max|clamp)\((.*)\)$/)
  if (mathFunction) {
    const args = splitArguments(mathFunction[2]).map((arg) => evaluateLength(arg, viewportWidth))
    if (mathFunction[1] === 'min') return Math.min(...args)
    if (mathFunction[1] === 'max') return Math.max(...args)
    return Math.max(args[0], Math.min(args[1], args[2]))
  }
  const calc = value.match(/^calc\((.*)\)$/)
  if (calc) {
    const parts = calc[1].split(/\s+([+-])\s+/)
    let total = evaluateLength(parts[0], viewportWidth)
    for (let index = 1; index < parts.length; index += 2) {
      const operand = evaluateLength(parts[index + 1], viewportWidth)
      total = parts[index] === '-' ? total - operand : total + operand
    }
    return total
  }
  throw new Error(`unsupported length expression: ${value}`)
}

test('mobile document list cancels sticky first column and wraps long document names', () => {
  const rowHtml = renderToStaticMarkup(React.createElement(DocumentListRow, {
    document: {
      document_id: 'document-1',
      title: '一份很长的合成文档标题，用来验证移动端换行',
      file_name: 'synthetic-source.md',
      file_sha256: 'a'.repeat(64),
      corpus_id: 'corpus-1',
      group_id: 'group-1',
      source_format: 'md',
      chunk_count: 3,
      ingest_status: 'not_started',
      status: 'parsed',
      unresolved_pages: [],
    },
    jobs: [],
    canWrite: false,
    submitting: false,
    onOpenDetails: () => {},
    onIngest: () => {},
    onCancelJob: () => {},
  }))
  assert.equal(
    (rowHtml.match(/class="document-name"/g) ?? []).length,
    1,
    'document-list selector anchor should match the unique .document-name structure',
  )
  const mobile = mediaBlock('(max-width: 760px)')

  const headRule = ruleBody(mobile, documentHeadSelector)
  assert.match(headRule, /position:\s*static;/, 'document-list header first cell must not be sticky on mobile')
  assert.doesNotMatch(headRule, /position:\s*sticky/)

  const cellRule = ruleBody(mobile, documentCellSelector)
  assert.match(cellRule, /position:\s*static;/, 'document-list body first cell must not be sticky on mobile')
  assert.match(cellRule, /white-space:\s*normal;/, 'document-list first cell must allow wrapping')
  assert.match(cellRule, /width:\s*min\(240px,\s*68vw\);/, 'document-list first column must stay bounded')
  assert.doesNotMatch(cellRule, /overflow(-x)?:\s*(hidden|clip)/)

  const nameRule = ruleBody(mobile, `${documentNameSelector} .document-name`)
  assert.match(nameRule, /min-width:\s*0;/)
  assert.match(nameRule, /max-width:\s*min\(220px,\s*calc\(68vw - 20px\)\);/)
  const nameTextRule = ruleBody(mobile, `${documentNameSelector} .document-name > div`)
  assert.match(nameTextRule, /min-width:\s*0;/)
  const strongRule = ruleBody(mobile, `${documentNameSelector} .document-name strong`)
  assert.match(strongRule, /white-space:\s*normal;/)
  assert.match(strongRule, /overflow-wrap:\s*anywhere;/)

  assert.match(
    ruleBody(mobile, '.ops-table .openui-table-cell:first-child'),
    /position:\s*sticky;/,
    'other mobile tables should keep their existing sticky first column',
  )
  assert.match(ruleBody(stylesSource, '.table-wrap'), /overflow-x:\s*auto;/)
  assert.match(ruleBody(mobile, '.ops-table'), /min-width:\s*680px;/)
})

test('desktop document list caps the title column and wraps long names without clipping', () => {
  const desktop = mediaBlock('(min-width: 761px)')
  const headRule = ruleBody(desktop, documentHeadSelector)
  const cellRule = ruleBody(desktop, documentCellSelector)

  assert.match(headRule, /max-width:\s*min\(360px,\s*38vw\)/)
  assert.match(cellRule, /max-width:\s*min\(360px,\s*38vw\)/)
  assert.doesNotMatch(cellRule, /overflow(-x)?:\s*(hidden|clip)/)

  const nameRule = ruleBody(desktop, `${documentNameSelector} .document-name`)
  assert.match(nameRule, /max-width:\s*min\(360px,\s*38vw\)/)
  assert.doesNotMatch(nameRule, /overflow(-x)?:\s*(hidden|clip)/)

  const strongRule = ruleBody(desktop, `${documentNameSelector} .document-name strong`)
  assert.match(strongRule, /white-space:\s*normal;/)
  assert.match(strongRule, /overflow-wrap:\s*anywhere;/)
  assert.doesNotMatch(strongRule, /overflow(-x)?:\s*(hidden|clip)|text-overflow:\s*ellipsis/)

  assert.match(ruleBody(stylesSource, '.table-wrap'), /overflow-x:\s*auto;/)
  assert.match(ruleBody(stylesSource, '.ops-table'), /min-width:\s*700px;/)
  assert.doesNotMatch(desktop, /\.row-actions\s*\{|display:\s*none|visibility:\s*hidden/)
})

test('mobile document list reserves readable column and title widths', () => {
  const mobile = mediaBlock('(max-width: 760px)')
  const headRule = ruleBody(mobile, documentHeadSelector)
  const cellRule = ruleBody(mobile, documentCellSelector)
  const nameRule = ruleBody(mobile, `${documentNameSelector} .document-name`)
  const nameTextRule = ruleBody(mobile, `${documentNameSelector} .document-name > div`)
  const strongRule = ruleBody(mobile, `${documentNameSelector} .document-name strong`)

  assert.match(nameTextRule, /min-width:\s*0;/)
  assert.match(
    nameTextRule,
    /flex:\s*1 1 0;/,
    'document title text wrapper should fill the remaining mobile title width',
  )

  const headMinWidth = declarationValue(headRule, 'min-width')
  const cellMinWidth = declarationValue(cellRule, 'min-width')
  const nameWidth = declarationValue(nameRule, 'width')

  for (const viewportWidth of [320, 390, 760]) {
    const headMinimum = evaluateLength(headMinWidth, viewportWidth)
    const cellMinimum = evaluateLength(cellMinWidth, viewportWidth)
    assert.ok(
      cellMinimum >= 220 && cellMinimum <= 240,
      `document first column minimum width should stay between 220px and 240px at ${viewportWidth}px, got ${cellMinimum}px`,
    )
    assert.ok(
      Math.abs(headMinimum - cellMinimum) < 0.01,
      `document header minimum width should match the body column at ${viewportWidth}px`,
    )
    const titleWidth = evaluateLength(nameWidth, viewportWidth) - 16 - 8
    assert.ok(
      titleWidth >= 170 && titleWidth <= 200,
      `document title should retain 170px to 200px of horizontal space at ${viewportWidth}px, got ${titleWidth}px`,
    )
  }

  assert.doesNotMatch(cellRule, /overflow(-x)?:\s*(hidden|clip)/)
  assert.doesNotMatch(nameRule, /overflow(-x)?:\s*(hidden|clip)/)
  assert.doesNotMatch(nameRule, /(?:^|[;\s])(?:display:\s*none|visibility:\s*hidden|height:\s*)/)
  assert.doesNotMatch(strongRule, /overflow(-x)?:\s*(hidden|clip)|text-overflow:\s*ellipsis|font-size:/)
})
