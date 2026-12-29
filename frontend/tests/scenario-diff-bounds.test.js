import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  SCENARIO_DIFF_VERSION_OPTION_LIMIT,
  scenarioDiffVersionOptions,
} from '../src/scenario-diff-state.js'

const scenariosPageSource = readFileSync(new URL('../src/pages/scenarios-page.jsx', import.meta.url), 'utf8')
const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

test('version diff options stay bounded for huge and malformed versions', () => {
  const huge = scenarioDiffVersionOptions({
    fromVersion: 999_999_999,
    toVersion: 1_000_000_000,
  })
  assert.equal(huge.status, 'truncated')
  assert.equal(huge.truncated, true)
  assert.equal(huge.options.length, SCENARIO_DIFF_VERSION_OPTION_LIMIT)
  assert.equal(huge.totalOptionCount, 999_999_999)
  assert.equal(huge.omittedOptionCount, 999_999_999 - SCENARIO_DIFF_VERSION_OPTION_LIMIT)
  assert.ok(huge.options.some((option) => option.value === '999999999'))
  assert.match(huge.message, /超过 200 个展示上限/)
  assert.match(huge.message, /未列出/)

  const oldSelection = scenarioDiffVersionOptions({ fromVersion: 1, toVersion: 10_000 })
  assert.equal(oldSelection.status, 'truncated')
  assert.equal(oldSelection.options.length, SCENARIO_DIFF_VERSION_OPTION_LIMIT)
  assert.equal(oldSelection.options[0].value, '1')
  assert.ok(oldSelection.options.some((option) => option.value === '9999'))
  assert.match(oldSelection.message, /当前选中的 v1/)

  assert.deepEqual(scenarioDiffVersionOptions({ fromVersion: 1, toVersion: 3 }), {
    status: 'ready',
    fromVersion: 1,
    toVersion: 3,
    options: [
      { value: '1', label: 'v1' },
      { value: '2', label: 'v2' },
    ],
    totalOptionCount: 2,
    truncated: false,
    omittedOptionCount: 0,
    message: '',
  })

  for (const malformed of [
    { fromVersion: 1, toVersion: Number.POSITIVE_INFINITY },
    { fromVersion: 1, toVersion: Number.NaN },
    { fromVersion: 1, toVersion: 1.5 },
    { fromVersion: 1, toVersion: 1 },
    { fromVersion: 5, toVersion: 5 },
    { fromVersion: 6, toVersion: 5 },
    { fromVersion: 'bad', toVersion: 3 },
    { fromVersion: null, toVersion: 'not-a-version' },
    { fromVersion: 1, toVersion: Number.MAX_SAFE_INTEGER + 1 },
  ]) {
    const result = scenarioDiffVersionOptions(malformed)
    assert.equal(result.status, 'unavailable')
    assert.deepEqual(result.options, [])
    assert.equal(result.truncated, false)
    assert.match(result.message, /版本信息无效/)
  }
})

test('scenario diff page renders bounded options with explicit truncated and unavailable states', () => {
  assert.doesNotMatch(scenariosPageSource, /Array\.from\(\{\s*length:\s*scenarioDiff\.toVersion - 1/)
  assert.match(scenariosPageSource, /scenarioDiffVersionOptions\(/)
  assert.match(scenariosPageSource, /scenarioDiffVersions\.options/)
  assert.match(scenariosPageSource, /title="版本选项已截断"/)
  assert.match(scenariosPageSource, /title="版本选项不可用"/)
  assert.match(scenariosPageSource, /scenarioDiffChanges/)
})

test('loadScenarioDiff rejects malformed version identifiers before any API request', async () => {
  const start = mainSource.indexOf('async function loadScenarioDiff(')
  const end = mainSource.indexOf('function requestDeactivateScenario(', start)
  assert.ok(start >= 0 && end > start)
  const body = mainSource.slice(start, end)
  for (const [fromVersion, toVersion] of [
    [5, 5],
    [6, 5],
    [1, Number.POSITIVE_INFINITY],
    [1, Number.NaN],
    ['bad', 2],
    [true, 2],
  ]) {
    let calls = 0
    let dialog = null
    const setScenarioDiff = (update) => {
      dialog = typeof update === 'function' ? update(dialog) : update
    }
    const loadScenarioDiff = new Function(
      'scenariosApi',
      'sessionEpoch',
      'setScenarioDiff',
      `${body}\nreturn loadScenarioDiff`,
    )({
      diff: async () => {
        calls += 1
        return { changes: [] }
      },
    }, { current: 0 }, setScenarioDiff)

    await loadScenarioDiff('sample-template', '合成场景', fromVersion, toVersion)
    assert.equal(calls, 0)
    assert.equal(dialog.loading, false)
    assert.match(dialog.error, /版本信息无效/)
    assert.deepEqual(dialog.changes, [])
  }
})
