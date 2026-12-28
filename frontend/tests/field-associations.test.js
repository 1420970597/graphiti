import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let Field
let Input
let ScenarioNumberInput
let ScenarioObjectKey

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'field-associations-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code
            .replace("createRoot(document.getElementById('app')).render(<App />)", '')
            .concat('\nexport { Field, Input, ScenarioNumberInput, ScenarioObjectKey }\n')
          : undefined
      },
    }],
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    Field,
    Input,
    ScenarioNumberInput,
    ScenarioObjectKey,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function markupFor(element) {
  return renderToStaticMarkup(element)
}

function labelTarget(markup, label) {
  return markup.match(new RegExp(`<label\\b[^>]*for="([^"]+)"[^>]*>${label}</label>`))?.[1] ?? ''
}

function inputTag(markup, name) {
  return markup.match(new RegExp(`<input\\b[^>]*name="${name}"[^>]*>`))?.[0] ?? ''
}

test('Field associates a single control across multiple children without marking hint nodes', () => {
  const markup = markupFor(
    React.createElement(
      Field,
      { label: '场景字段', error: '字段值无效。' },
      React.createElement(Input, { name: 'field_value', 'aria-describedby': 'field-hint', required: true }),
      React.createElement('span', { id: 'field-hint', className: 'secondary-text' }, '请填写字段值'),
    ),
  )
  const input = inputTag(markup, 'field_value')
  const inputId = input.match(/\bid="([^"]+)"/)?.[1] ?? ''
  const describedBy = input.match(/\baria-describedby="([^"]+)"/)?.[1] ?? ''

  assert.ok(inputId)
  assert.equal(labelTarget(markup, '场景字段'), inputId)
  assert.equal(input.includes('aria-invalid="true"'), true)
  assert.deepEqual(describedBy.split(/\s+/).sort(), ['field-hint', `${inputId}-error`].sort())
  assert.match(markup, new RegExp(`<span id="${inputId}-error" class="field-error" role="alert">字段值无效。</span>`))
  assert.equal(markup.match(/<span id="field-hint"/g)?.length, 1)
})

test('Field uses an explicit field id when the control has none and preserves existing control ids', () => {
  const explicitMarkup = markupFor(
    React.createElement(
      Field,
      { id: 'scenario-fixed-field', label: '固定字段' },
      React.createElement(Input, { name: 'fixed_value' }),
    ),
  )
  const explicitInput = inputTag(explicitMarkup, 'fixed_value')

  assert.equal(explicitInput.match(/\bid="([^"]+)"/)?.[1], 'scenario-fixed-field')
  assert.equal(labelTarget(explicitMarkup, '固定字段'), 'scenario-fixed-field')

  const existingMarkup = markupFor(
    React.createElement(
      Field,
      { id: 'ignored-field-id', label: '已有字段' },
      React.createElement(Input, { id: 'existing-control-id', name: 'existing_value', 'aria-describedby': 'existing-hint' }),
    ),
  )
  const existingInput = inputTag(existingMarkup, 'existing_value')

  assert.equal(existingInput.match(/\bid="([^"]+)"/)?.[1], 'existing-control-id')
  assert.equal(labelTarget(existingMarkup, '已有字段'), 'existing-control-id')
  assert.equal(existingInput.match(/\baria-describedby="([^"]+)"/)?.[1], 'existing-hint')
})

test('scenario editor inline error inputs keep label association through shared Field', () => {
  const keyMarkup = markupFor(
    React.createElement(ScenarioObjectKey, {
      fieldKey: 'area',
      existingKeys: ['area'],
      onCommit: () => {},
    }),
  )
  const keyInput = keyMarkup.match(/<input\b[^>]*>/)?.[0] ?? ''
  const keyInputId = keyInput.match(/\bid="([^"]+)"/)?.[1] ?? ''

  assert.ok(keyInputId)
  assert.equal(labelTarget(keyMarkup, '字段名称'), keyInputId)

  const numberMarkup = markupFor(
    React.createElement(ScenarioNumberInput, { value: 1, onChange: () => {} }),
  )
  const numberInput = numberMarkup.match(/<input\b[^>]*>/)?.[0] ?? ''
  const numberInputId = numberInput.match(/\bid="([^"]+)"/)?.[1] ?? ''

  assert.ok(numberInputId)
  assert.equal(labelTarget(numberMarkup, '字段值'), numberInputId)
})

test('Field associates an explicit hint and combines it with the error description', () => {
  const hinted = markupFor(
    React.createElement(
      Field,
      { label: '有提示字段', hint: '最多 100 个，每个最多 200 字符。' },
      React.createElement(Input, { name: 'hinted_value' }),
    ),
  )
  const hintedInput = inputTag(hinted, 'hinted_value')
  const hintedInputId = hintedInput.match(/\bid="([^"]+)"/)?.[1] ?? ''
  const hintId = `${hintedInputId}-hint`

  assert.ok(hintedInputId)
  assert.equal(hintedInput.match(/\baria-describedby="([^"]+)"/)?.[1], hintId)
  assert.match(hinted, new RegExp(`<span id="${hintId}" class="secondary-text field-hint">最多 100 个，每个最多 200 字符。</span>`))
  assert.doesNotMatch(hintedInput, /\baria-invalid=/)

  const errored = markupFor(
    React.createElement(
      Field,
      { label: '有提示字段', hint: '提示文本', error: '字段值无效。' },
      React.createElement(Input, { name: 'hinted_value' }),
    ),
  )
  const erroredInput = inputTag(errored, 'hinted_value')
  const erroredInputId = erroredInput.match(/\bid="([^"]+)"/)?.[1] ?? ''
  assert.deepEqual(
    erroredInput.match(/\baria-describedby="([^"]+)"/)?.[1].split(/\s+/).sort(),
    [`${erroredInputId}-error`, `${erroredInputId}-hint`].sort(),
  )
  assert.equal(erroredInput.includes('aria-invalid="true"'), true)
})

test('Field leaves leading hint nodes untouched and supports compound controls', () => {
  function CompoundInput({ name, ...props }) {
    return React.createElement('input', { ...props, name, 'data-compound': 'true' })
  }
  const markup = markupFor(
    React.createElement(
      Field,
      { label: '复合字段' },
      React.createElement('span', { className: 'secondary-text' }, '先展示的提示'),
      React.createElement(CompoundInput, { name: 'compound_value', 'aria-describedby': 'compound-hint' }),
      React.createElement('span', { id: 'compound-hint' }, '复合提示'),
    ),
  )
  const input = inputTag(markup, 'compound_value')
  const inputId = input.match(/\bid="([^"]+)"/)?.[1] ?? ''

  assert.ok(inputId)
  assert.equal(labelTarget(markup, '复合字段'), inputId)
  assert.equal(input.includes('data-compound="true"'), true)
  assert.equal(input.match(/\baria-describedby="([^"]+)"/)?.[1], 'compound-hint')
  assert.match(markup, /<span class="secondary-text">先展示的提示<\/span>/)
  assert.match(markup, /<span id="compound-hint">复合提示<\/span>/)
})
