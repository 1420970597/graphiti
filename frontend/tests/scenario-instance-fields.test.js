import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let ScenarioInstanceFields

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ ScenarioInstanceFields } = await vite.ssrLoadModule('/src/ScenarioInstanceFields.jsx'))
})

after(async () => {
  await vite?.close()
})

const publishedScenarioFixture = {
  template_id: 'fixture-template',
  version: 2,
  name: 'Synthetic Published Scenario',
  description: 'Synthetic base description',
  initial_situation: { area: 'north', weather: 'clear' },
  forces: [{ id: 'blue', units: [{ id: 'unit-1' }] }],
  objectives: ['Synthetic base objective'],
  constraints: ['Synthetic base constraint'],
  parameters: { sea_state: 1, visibility: 'clear' },
  status: 'published',
}

function renderFields(props = {}) {
  return renderToStaticMarkup(React.createElement(ScenarioInstanceFields, {
    template: publishedScenarioFixture,
    draft: { parametersJson: '{"sea_state":3}', overridesJson: '{"description":"Synthetic override"}' },
    onFieldChange: () => {},
    ...props,
  }))
}

test('renders instance fields and diff preview for a published synthetic scenario', () => {
  const markup = renderFields()

  assert.match(markup, /data-template-key="fixture-template:2"/)
  assert.match(markup, /实例参数与允许覆盖（可选） · 2 项覆盖/)
  assert.match(markup, /实例参数 JSON 对象/)
  assert.match(markup, /允许覆盖字段 JSON 对象/)
  assert.match(markup, /实例差异预览/)
  assert.match(markup, /2 项字段变化/)
  assert.match(markup, /\/parameters\/sea_state/)
  assert.match(markup, /1 → 3/)
  assert.match(markup, /&quot;Synthetic base description&quot; → &quot;Synthetic override&quot;/)
  assert.doesNotMatch(markup, /选择已发布场景版本后可预览实例差异/)
})

test('keeps valid fields visible while surfacing invalid JSON draft errors', () => {
  const markup = renderFields({
    draft: { parametersJson: '[]', overridesJson: '{"description":1}' },
  })

  assert.match(markup, /· JSON 待修正/)
  assert.match(markup, /实例参数格式无效/)
  assert.match(markup, /允许覆盖格式无效/)
  assert.match(markup, /实例参数 JSON 对象/)
  assert.match(markup, /允许覆盖字段 JSON 对象/)
  assert.doesNotMatch(markup, /实例差异预览/)
})

test('renders an explicit empty state until a published template is selected', () => {
  const markup = renderFields({ template: null, draft: { parametersJson: '{}', overridesJson: '{}' } })

  assert.match(markup, /data-template-key=""/)
  assert.match(markup, /· 未覆盖/)
  assert.match(markup, /选择已发布场景版本后可预览实例差异/)
  assert.doesNotMatch(markup, /实例差异预览/)
})
