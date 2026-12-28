import assert from 'node:assert/strict'
import test from 'node:test'
import {
  SCENARIO_NAME_MAX_LENGTH,
  SCENARIO_NAME_REQUIRED_ERROR,
  SCENARIO_NAME_TOO_LONG_ERROR,
  jsonValueType,
  parseScenarioNumberDraft,
  parseScenarioEditorJson,
  removeArrayItem,
  removeObjectField,
  renameObjectField,
  replaceArrayItem,
  replaceObjectField,
  validateScenarioName,
} from '../src/scenario-editor-state.js'

test('structured editor accepts existing nested scenario values without flattening them', () => {
  const situation = {
    start_time: '2030-04-01T08:00:00Z',
    location: { area: 'north', coordinates: [12.5, 42.1] },
    force_ids: ['blue-1'],
  }
  const forces = [{ id: 'blue-1', units: [{ id: 'unit-1', equipment: ['radar'] }] }]

  assert.deepEqual(parseScenarioEditorJson(JSON.stringify(situation), 'object'), {
    valid: true,
    value: situation,
    error: '',
  })
  assert.deepEqual(parseScenarioEditorJson(JSON.stringify(forces), 'forces').value, forces)
  assert.equal(parseScenarioEditorJson('["objective"]', 'strings').valid, true)
})

test('structured editor rejects invalid JSON and incompatible top-level shapes', () => {
  assert.equal(parseScenarioEditorJson('{', 'object').valid, false)
  assert.equal(parseScenarioEditorJson('[]', 'object').valid, false)
  assert.equal(parseScenarioEditorJson('[1]', 'forces').valid, false)
  assert.equal(parseScenarioEditorJson('[1]', 'strings').valid, false)
})

test('key, nested value, and list operations preserve the remaining data', () => {
  const object = { old_key: { nested: [1, true] }, retained: 'text' }
  const renamed = renameObjectField(object, 'old_key', 'new_key')
  const changed = replaceObjectField(renamed, 'new_key', { nested: [2, true] })
  assert.deepEqual(changed, { new_key: { nested: [2, true] }, retained: 'text' })
  assert.deepEqual(removeObjectField(changed, 'retained'), { new_key: { nested: [2, true] } })

  assert.deepEqual(replaceArrayItem(['first', 'second'], 1, 'updated'), ['first', 'updated'])
  assert.deepEqual(removeArrayItem(['first', 'second'], 0), ['second'])
  assert.equal(jsonValueType(changed.new_key), 'object')
  assert.equal(jsonValueType(changed.new_key.nested), 'array')
  assert.equal(jsonValueType(0), 'number')
  assert.equal(jsonValueType(false), 'boolean')
  assert.equal(jsonValueType(null), 'null')
  assert.equal(jsonValueType('text'), 'string')
})

test('numeric editor preserves signed and decimal input while validating complete values', () => {
  assert.deepEqual(parseScenarioNumberDraft('-'), {
    valid: false,
    value: null,
    error: '请输入有效数字。',
  })
  assert.deepEqual(parseScenarioNumberDraft('-12.5'), { valid: true, value: -12.5, error: '' })
  assert.deepEqual(parseScenarioNumberDraft('.25'), { valid: true, value: 0.25, error: '' })
  assert.equal(parseScenarioNumberDraft('1e3').value, 1000)
  assert.equal(parseScenarioNumberDraft('Infinity').valid, false)
})

test('scenario draft names require visible text and reject blank or overlong values', () => {
  assert.deepEqual(validateScenarioName('  Synthetic scenario  '), {
    valid: true,
    value: 'Synthetic scenario',
    error: '',
  })
  for (const blank of ['', ' ', '\t\n  ', null, undefined]) {
    assert.deepEqual(validateScenarioName(blank), {
      valid: false,
      value: '',
      error: SCENARIO_NAME_REQUIRED_ERROR,
    })
  }
  assert.deepEqual(validateScenarioName('S'.repeat(SCENARIO_NAME_MAX_LENGTH + 1)), {
    valid: false,
    value: '',
    error: SCENARIO_NAME_TOO_LONG_ERROR,
  })
})
