import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildScenarioInstanceRequest,
  createEmptyScenarioInstanceDraft,
  createScenarioInstanceFormState,
  diffScenarioInstance,
  formatScenarioInstanceChange,
  parseScenarioInstanceDraft,
  parseScenarioInstanceOverrides,
  parseScenarioInstanceParameters,
  scenarioTemplateKey,
  syncScenarioInstanceFormState,
  updateScenarioInstanceFormDraft,
} from '../src/scenario-instance-state.js'

const template = {
  template_id: 'template-1',
  version: 2,
  name: 'Coastal planning',
  description: 'Base description',
  initial_situation: { area: 'north' },
  forces: [{ id: 'blue', units: [{ id: 'unit-1' }] }],
  objectives: ['Base objective'],
  constraints: ['Base constraint'],
  parameters: { sea_state: 1, visibility: 'clear', nested: { enabled: true } },
}

test('instance draft state is scoped to the chosen template and safely resets on change', () => {
  const initial = createScenarioInstanceFormState('template-1:2')
  assert.deepEqual(initial, {
    templateKey: 'template-1:2',
    draft: createEmptyScenarioInstanceDraft(),
  })
  const edited = updateScenarioInstanceFormDraft(initial, 'parametersJson', '{"sea_state":3}')
  assert.equal(edited.templateKey, 'template-1:2')
  assert.equal(edited.draft.parametersJson, '{"sea_state":3}')
  assert.equal(syncScenarioInstanceFormState(edited, 'template-1:2'), edited)
  assert.notEqual(syncScenarioInstanceFormState(edited, 'template-2:1').draft.parametersJson, '{"sea_state":3}')
  assert.deepEqual(syncScenarioInstanceFormState(edited, 'template-2:1'), {
    templateKey: 'template-2:1',
    draft: createEmptyScenarioInstanceDraft(),
  })
  assert.equal(updateScenarioInstanceFormDraft(initial, 'unknown', 'x'), initial)
  assert.equal(scenarioTemplateKey(template), 'template-1:2')
  assert.equal(scenarioTemplateKey(null), '')
})

test('parameters and overrides are validated as JSON objects with allowed field shapes', () => {
  assert.deepEqual(parseScenarioInstanceParameters(''), { valid: true, value: {}, error: '' })
  assert.deepEqual(parseScenarioInstanceParameters('{"sea_state":3}'), {
    valid: true,
    value: { sea_state: 3 },
    error: '',
  })
  assert.equal(parseScenarioInstanceParameters('[]').valid, false)
  assert.match(parseScenarioInstanceParameters('{').error, /有效 JSON/)
  assert.match(parseScenarioInstanceParameters('"text"').error, /JSON 对象/)

  assert.equal(parseScenarioInstanceOverrides('{"description":"copy","parameters":{"sea_state":2}}').valid, true)
  assert.match(parseScenarioInstanceOverrides('{"source_reference":"x"}').error, /不允许/)
  assert.match(parseScenarioInstanceOverrides('{"description":1}').error, /数据类型无效/)
  assert.match(parseScenarioInstanceOverrides('{"initial_situation":[]}').error, /数据类型无效/)
  assert.match(parseScenarioInstanceOverrides('{"forces":["unit"]}').error, /数据类型无效/)
  assert.match(parseScenarioInstanceOverrides('{"objectives":[1]}').error, /数据类型无效/)
  assert.match(parseScenarioInstanceOverrides('{"constraints":"hold"}').error, /数据类型无效/)
  assert.match(parseScenarioInstanceOverrides('{"parameters":[]}').error, /数据类型无效/)
})

test('draft parsing surfaces per-field errors and only returns usable parsed objects', () => {
  const valid = parseScenarioInstanceDraft({
    parametersJson: '{"sea_state":3}',
    overridesJson: '{"description":"Instance copy"}',
  })
  assert.equal(valid.valid, true)
  assert.deepEqual(valid.inputParameters, { sea_state: 3 })
  assert.deepEqual(valid.overrides, { description: 'Instance copy' })
  assert.equal(valid.error, '')

  const invalid = parseScenarioInstanceDraft({
    parametersJson: '[]',
    overridesJson: '{"description":"Instance copy"}',
  })
  assert.equal(invalid.valid, false)
  assert.match(invalid.parametersError, /JSON 对象/)
  assert.equal(invalid.overridesError, '')
  assert.deepEqual(invalid.overrides, { description: 'Instance copy' })
})

test('diff preview matches exact changed fields without mutating the template', () => {
  const original = structuredClone(template)
  const changes = diffScenarioInstance(template, {
    inputParameters: { sea_state: 3, 'a/b~c': true },
    overrides: {
      description: 'Instance copy',
      initial_situation: { area: 'south' },
      objectives: ['Hold north'],
    },
  })

  assert.deepEqual(template, original)
  assert.deepEqual(changes, [
    {
      path: '/description',
      before: 'Base description',
      after: 'Instance copy',
      before_present: true,
      after_present: true,
    },
    {
      path: '/initial_situation/area',
      before: 'north',
      after: 'south',
      before_present: true,
      after_present: true,
    },
    {
      path: '/objectives',
      before: ['Base objective'],
      after: ['Hold north'],
      before_present: true,
      after_present: true,
    },
    {
      path: '/parameters/a~1b~0c',
      before: null,
      after: true,
      before_present: false,
      after_present: true,
    },
    {
      path: '/parameters/sea_state',
      before: 1,
      after: 3,
      before_present: true,
      after_present: true,
    },
  ])
  assert.equal(changes[3].after, true)
  assert.equal(formatScenarioInstanceChange(changes[3]), '新增 true')
  assert.equal(formatScenarioInstanceChange(changes[4]), '1 → 3')
  assert.deepEqual(diffScenarioInstance(template), [])
})

test('diff preview reports removed parameters when an override replaces parameters', () => {
  const changes = diffScenarioInstance(template, {
    overrides: { parameters: { sea_state: 4 } },
  })
  assert.deepEqual(changes.map((change) => change.path), [
    '/parameters/nested',
    '/parameters/sea_state',
    '/parameters/visibility',
  ])
  assert.equal(changes[0].after_present, false)
  assert.equal(changes[1].before, 1)
  assert.equal(changes[1].after, 4)
  assert.equal(formatScenarioInstanceChange(changes[0]), '移除 {"enabled":true}')
})

test('builds the scenario snapshot request from validated instance inputs', () => {
  assert.deepEqual(buildScenarioInstanceRequest({
    template,
    graphScope: ' public-books ',
    draft: {
      parametersJson: '{"sea_state":3}',
      overridesJson: '{"description":"Instance copy"}',
    },
  }), {
    template_id: 'template-1',
    template_version: 2,
    graph_scope: 'public-books',
    input_parameters: { sea_state: 3 },
    overrides: { description: 'Instance copy' },
  })
  assert.throws(() => buildScenarioInstanceRequest({
    template: null,
    graphScope: 'public-books',
    draft: createEmptyScenarioInstanceDraft(),
  }), /已发布场景/)
  assert.throws(() => buildScenarioInstanceRequest({
    template,
    graphScope: ' ',
    draft: createEmptyScenarioInstanceDraft(),
  }), /图谱范围/)
  assert.throws(() => buildScenarioInstanceRequest({
    template,
    graphScope: 'public-books',
    draft: { parametersJson: '[]', overridesJson: '{}' },
  }), /JSON 对象/)
})
