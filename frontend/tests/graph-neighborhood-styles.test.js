import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const styles = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

function mediaBlock(query) {
  const marker = `@media ${query} {`
  const start = styles.indexOf(marker)
  assert.notEqual(start, -1, `missing ${marker}`)
  let depth = 0
  for (let index = start; index < styles.length; index += 1) {
    if (styles[index] === '{') depth += 1
    if (styles[index] === '}') {
      depth -= 1
      if (depth === 0) return styles.slice(start, index + 1)
    }
  }
  throw new Error(`unterminated ${marker}`)
}

function relationDetailScrollMargin(css) {
  const match = css.match(/\.graph-relation-detail\s*\{[^}]*scroll-margin-top:\s*([^;]+);/)
  assert.ok(match, 'missing .graph-relation-detail scroll-margin-top')
  const value = match[1].trim()
  assert.match(value, /^\d+(?:\.\d+)?px$/, `expected px scroll-margin-top, got ${value}`)
  return Number.parseFloat(value)
}

test('relation evidence jumps clear sticky headers on desktop and both mobile layouts', () => {
  const desktop = relationDetailScrollMargin(styles)
  assert.ok(desktop >= 53 + 16, `desktop margin ${desktop}px must clear the 53px sticky topbar with spacing`)

  const mobile = relationDetailScrollMargin(mediaBlock('(max-width: 760px)'))
  assert.ok(mobile >= 100 + 16, `mobile margin ${mobile}px must clear the sticky single-row navigation with spacing`)

  const narrowMobile = relationDetailScrollMargin(mediaBlock('(max-width: 430px)'))
  assert.ok(
    narrowMobile >= 156 + 16,
    `narrow mobile margin ${narrowMobile}px must clear the 156px two-row sticky navigation with spacing`,
  )
})
