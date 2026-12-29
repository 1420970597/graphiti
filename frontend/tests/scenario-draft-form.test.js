import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let ScenarioDraftForm
let SCENARIO_NAME_REQUIRED_ERROR

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'scenario-draft-form-test-entrypoint',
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
  ;({
    ScenarioDraftForm,
  } = await vite.ssrLoadModule('/src/main.jsx'))
  ;({
    SCENARIO_NAME_REQUIRED_ERROR,
  } = await vite.ssrLoadModule('/src/scenario-editor-state.js'))
})

after(async () => {
  await vite?.close()
})

const newScenarioDialog = {
  templateId: '',
  title: '新建场景模板',
  schema_version: 'scenario.template.v1',
  name: '',
  description: '',
  initial_situation: '{}',
  forces: '[]',
  objectives: '[]',
  constraints: '[]',
  stages: '[]',
  parameters: '{}',
  units: '{}',
  unit_system: '',
  source: '{}',
  source_reference: '',
}

function renderForm(props = {}) {
  return renderToStaticMarkup(React.createElement(ScenarioDraftForm, {
    dialog: newScenarioDialog,
    saving: false,
    error: '',
    nameError: '',
    nameInputRef: null,
    onNameChange: () => {},
    onNameInvalid: () => {},
    onSubmit: () => {},
    onCancel: () => {},
    ...props,
  }))
}

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

test('scenario draft form keeps submit controls and remaining fields for a valid draft', () => {
  const markup = renderForm()

  assert.match(markup, /<form class="form-grid">/)
  assert.match(markup, /name="name"/)
  assert.match(markup, /name="initial_situation"/)
  assert.match(markup, /name="forces"/)
  assert.match(markup, /name="objectives"/)
  assert.match(markup, /name="constraints"/)
  assert.match(markup, /name="stages"/)
  assert.match(markup, /name="units"/)
  assert.match(markup, /name="unit_system"/)
  assert.match(markup, /name="source"/)
  assert.match(markup, /name="schema_version"/)
  const parametersField = markup.match(/<textarea\b[^>]*name="parameters"[^>]*>/)?.[0] ?? ''
  assert.ok(parametersField.includes('required=""'))
  assert.match(markup, /type="submit"/)
  assert.match(markup, /保存草稿/)
  assert.doesNotMatch(markup, /aria-invalid="true"/)
  assert.doesNotMatch(markup, /field-error/)
  assert.doesNotMatch(markup, /openui-input-error/)
})

test('scenario draft form renders a localized visible field error associated with the name input', () => {
  const markup = renderForm({ nameError: SCENARIO_NAME_REQUIRED_ERROR })
  const nameInput = markup.match(/<input\b[^>]*name="name"[^>]*>/)?.[0] ?? ''
  const inputId = nameInput.match(/\bid="([^"]+)"/)?.[1]
  const describedBy = nameInput.match(/\baria-describedby="([^"]+)"/)?.[1]

  assert.ok(inputId, 'name input should have an id')
  assert.equal(nameInput.includes('aria-invalid="true"'), true)
  assert.ok(describedBy, 'name input should describe its error')
  assert.match(markup, new RegExp(`<label\\b[^>]*for="${inputId}"[^>]*>场景名称</label>`))
  assert.match(markup, new RegExp(`<span id="${describedBy}" class="field-error" role="alert">${SCENARIO_NAME_REQUIRED_ERROR}</span>`))
  assert.match(markup, /class="[^"]*openui-input-error[^"]*"/)
  assert.match(markup, /场景名称不能为空。/)
})

test('scenario draft form keeps submit errors visible and disables submit and cancel while saving', () => {
  const errorMarkup = renderForm({ error: '场景模板保存失败，请重试。' })
  const savingMarkup = renderForm({ saving: true })

  assert.match(errorMarkup, /保存失败/)
  assert.match(errorMarkup, /场景模板保存失败，请重试。/)
  assert.match(savingMarkup, /type="submit" disabled=""/)
  assert.match(savingMarkup, /保存中…/)
  const cancelButton = savingMarkup.match(/<button\b[^>]*>取消<\/button>/)?.[0] ?? ''
  assert.ok(cancelButton, 'saving form should still render the cancel button')
  assert.match(cancelButton, /\bdisabled=""/)
})

test('scenario name validation wires focus, error clearing, and blank-name guard before requests', () => {
  assert.match(
    mainSource,
    /function handleScenarioNameInvalid\(event\)\s*\{[^}]*event\.preventDefault\(\)[^}]*scenarioNameInput\.current\?\.focus\(\)/s,
  )
  assert.match(
    mainSource,
    /function handleScenarioNameChange\(event\)\s*\{\s*if \(scenarioNameError && validateScenarioName\(event\.target\.value\)\.valid\)/s,
  )
  const saveStart = mainSource.indexOf('async function saveScenario(event)')
  const saveEnd = mainSource.indexOf('async function publishScenario(', saveStart)
  assert.notEqual(saveStart, -1)
  assert.notEqual(saveEnd, -1)
  const saveBody = mainSource.slice(saveStart, saveEnd)
  const validationIndex = saveBody.indexOf('validateScenarioName(form.get(\'name\'))')
  const requestIndex = saveBody.indexOf('scenariosApi.create(')
  assert.notEqual(validationIndex, -1)
  assert.ok(requestIndex > validationIndex)
  assert.match(
    saveBody.slice(validationIndex, requestIndex),
    /if \(!scenarioName\.valid\) \{[\s\S]*?setScenarioNameError\(scenarioName\.error\)[\s\S]*?scenarioNameInput\.current\?\.focus\(\)[\s\S]*?return\s*\}/,
  )
})
