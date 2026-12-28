import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const styles = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

function normalizeSelector(value) {
  return value.trim().replace(/\s+/g, ' ')
}

function ruleBody(css, selector) {
  const target = normalizeSelector(selector)
  const bodies = []
  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectors = match[1].split(',').map(normalizeSelector)
    if (selectors.includes(target)) bodies.push(match[2])
  }
  assert.ok(bodies.length > 0, `missing ${selector} rule`)
  return bodies.join(' ')
}

function declarationValue(body, property) {
  const match = body.match(new RegExp(`(?:^|[;\\s])${property}:\\s*([^;]+);`))
  assert.ok(match, `missing ${property} declaration`)
  return match[1].trim().replace(/\s*!important$/, '')
}

function parseHex(value) {
  const digits = value.trim().replace('#', '')
  const expanded = digits.length === 3
    ? digits.split('').map((digit) => digit + digit).join('')
    : digits
  assert.match(expanded, /^[0-9a-f]{6}$/i, `unsupported hex color ${value}`)
  return [0, 2, 4].map((index) => Number.parseInt(expanded.slice(index, index + 2), 16))
}

function parseColor(css, value) {
  const variable = value.match(/^var\((--[a-z0-9-]+)\)$/i)
  if (variable) {
    return parseColor(css, declarationValue(ruleBody(css, ':root'), variable[1]))
  }
  if (value.startsWith('#')) return { rgb: parseHex(value), alpha: 1 }
  const rgba = value.match(
    /^rgba\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)$/i,
  )
  assert.ok(rgba, `unsupported color ${value}`)
  return {
    rgb: rgba.slice(1, 4).map(Number),
    alpha: Number(rgba[4]),
  }
}

function compositeOver(foreground, background) {
  return foreground.rgb.map(
    (channel, index) => channel * foreground.alpha + background.rgb[index] * (1 - foreground.alpha),
  )
}

function linearize(channel) {
  const value = channel / 255
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
}

function relativeLuminance(rgb) {
  const [red, green, blue] = rgb.map(linearize)
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue
}

function contrastRatio(foregroundRgb, backgroundRgb) {
  const foreground = relativeLuminance(foregroundRgb)
  const background = relativeLuminance(backgroundRgb)
  return (Math.max(foreground, background) + 0.05) / (Math.min(foreground, background) + 0.05)
}

const rootBackground = parseColor(styles, declarationValue(ruleBody(styles, ':root'), 'background'))
const sidebarBackground = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.sidebar'), 'background'),
)
const topbarBackground = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.topbar'), 'background'),
)
const navLabelColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.nav-label'), 'color'),
)
const breadcrumbColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.breadcrumb'), 'color'),
)
const eyebrowColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.eyebrow'), 'color'),
)
const mutedColor = parseColor(styles, 'var(--muted)')
const emptyCellColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.empty-cell'), 'color'),
)
const jobEventTimeColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.job-event-list time'), 'color'),
)
const jobEventStateColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.job-event-state'), 'color'),
)
const topbarDateColor = parseColor(
  styles,
  declarationValue(ruleBody(styles, '.topbar-date'), 'color'),
)

// Every opaque surface that small text can render on across the workspace.
const textSurfaces = {
  'root page background': rootBackground,
  'white panel': { rgb: parseHex('#ffffff'), alpha: 1 },
  'hover row or enrichment panel': { rgb: parseHex('#fbfcfb'), alpha: 1 },
  'detail page cell': { rgb: parseHex('#f8faf9'), alpha: 1 },
  'table header': { rgb: parseHex('#f7f9f8'), alpha: 1 },
  'selected table row': { rgb: parseHex('#eef5f1'), alpha: 1 },
  'selected review item': { rgb: parseHex('#eaf4f0'), alpha: 1 },
  'selected relation option': { rgb: parseHex('#edf5f1'), alpha: 1 },
  'nav hover': { rgb: parseHex('#f0f5f2'), alpha: 1 },
}
// The sticky topbar can scroll over every surface, including the selected relation button.
const topbarBackdrops = {
  ...textSurfaces,
  'selected graph relation': { rgb: parseHex('#e6f2ed'), alpha: 1 },
}

function assertContrast(selector, color, background, context) {
  const ratio = contrastRatio(color.rgb, background.rgb)
  assert.ok(
    ratio >= 4.5,
    `${selector} contrast ${ratio.toFixed(2)}:1 must be at least 4.5:1 on ${context}`,
  )
}

test('small muted labels meet WCAG AA contrast in their actual background contexts', () => {
  const navLabelRatio = contrastRatio(navLabelColor.rgb, sidebarBackground.rgb)
  assert.ok(
    navLabelRatio >= 4.5,
    `.nav-label contrast ${navLabelRatio.toFixed(2)}:1 must be at least 4.5:1 on the sidebar`,
  )

  for (const [context, backdrop] of Object.entries(topbarBackdrops)) {
    const effectiveBackground = { rgb: compositeOver(topbarBackground, backdrop), alpha: 1 }
    assertContrast('.breadcrumb', breadcrumbColor, effectiveBackground, `the topbar over ${context}`)
    assertContrast('.topbar-date', topbarDateColor, effectiveBackground, `the topbar over ${context}`)
  }

  const eyebrowRatio = contrastRatio(eyebrowColor.rgb, rootBackground.rgb)
  assert.ok(
    eyebrowRatio >= 4.5,
    `.eyebrow contrast ${eyebrowRatio.toFixed(2)}:1 must be at least 4.5:1 on the page background`,
  )
})

test('muted text meets WCAG AA contrast on every surface it renders on', () => {
  for (const [context, backdrop] of Object.entries(textSurfaces)) {
    assertContrast('--muted', mutedColor, backdrop, context)
  }
})

test('empty table cell text meets WCAG AA contrast on table surfaces', () => {
  for (const context of ['white panel', 'hover row or enrichment panel', 'detail page cell']) {
    assertContrast('.empty-cell', emptyCellColor, textSurfaces[context], context)
  }
})

test('job event time and state text meet WCAG AA contrast on job surfaces', () => {
  for (const context of ['white panel', 'hover row or enrichment panel', 'detail page cell']) {
    assertContrast('.job-event-list time', jobEventTimeColor, textSurfaces[context], context)
    assertContrast('.job-event-state', jobEventStateColor, textSurfaces[context], context)
  }
})
