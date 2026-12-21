import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')
const documentNameSelector = '.ops-table:has(.document-name)'
const documentHeadSelector = `${documentNameSelector} .openui-table-head:first-child`
const documentCellSelector = `${documentNameSelector} .openui-table-cell:first-child`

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

test('mobile document list cancels sticky first column and wraps long document names', () => {
  assert.equal(
    (mainSource.match(/className="document-name"/g) ?? []).length,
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
