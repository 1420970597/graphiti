import assert from 'node:assert/strict'
import test from 'node:test'
import { mainSource } from './helpers/app-source.js'
import { normalizeSystemSettings } from '../src/api-data.js'
import { systemSettingsApi } from '../src/api.js'

function setupFetchFixture() {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem() {
      return null
    },
    setItem() {},
    removeItem() {},
  }
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, method: options.method ?? 'GET', body: options.body })
    return {
      ok: true,
      status: 200,
      headers: { get: () => null },
      json: async () => ({
        scenario_review_separation: false,
        scenario_review_separation_override: null,
      }),
    }
  }
  return {
    calls,
    restore() {
      globalThis.sessionStorage = previousSessionStorage
      globalThis.fetch = previousFetch
    },
  }
}

test('system settings normalize to a strict default-off display', () => {
  assert.deepEqual(normalizeSystemSettings(undefined), {
    scenario_review_separation: false,
    scenario_review_separation_override: null,
    scenario_review_separation_updated_at: '',
    scenario_review_separation_updated_by: '',
  })
  assert.equal(
    normalizeSystemSettings({ scenario_review_separation: 'true' }).scenario_review_separation,
    false,
  )
  assert.deepEqual(
    normalizeSystemSettings({
      scenario_review_separation: true,
      scenario_review_separation_override: true,
      scenario_review_separation_updated_at: '2026-12-23T00:00:00+00:00',
      scenario_review_separation_updated_by: 'admin',
    }),
    {
      scenario_review_separation: true,
      scenario_review_separation_override: true,
      scenario_review_separation_updated_at: '2026-12-23T00:00:00+00:00',
      scenario_review_separation_updated_by: 'admin',
    },
  )
})

test('system settings API reads and patches the administrator endpoint', async () => {
  const fixture = setupFetchFixture()
  try {
    await systemSettingsApi.get()
    await systemSettingsApi.update({ scenario_review_separation: true })

    assert.deepEqual(fixture.calls, [
      { url: '/api/v1/system-settings', method: 'GET', body: undefined },
      {
        url: '/api/v1/system-settings',
        method: 'PATCH',
        body: JSON.stringify({ scenario_review_separation: true }),
      },
    ])
  } finally {
    fixture.restore()
  }
})

test('system settings page exposes the four-eyes toggle with its risk indication', () => {
  const start = mainSource.indexOf('  function renderSettings()')
  const end = mainSource.indexOf('  function renderHelp()', start)
  assert.ok(start >= 0 && end > start)
  const view = mainSource.slice(start, end)

  assert.match(view, /<h2>场景审核四眼原则<\/h2>/)
  assert.match(view, /当前未开启四眼原则/)
  assert.match(view, /同一账号可以提交并审核自己的场景模板版本/)
  assert.match(view, /四眼原则已开启/)
  assert.match(view, /id="scenario-review-separation"/)
  assert.match(
    view,
    /onChange=\{\(event\) => saveScenarioReviewSeparation\(event\.target\.checked\)\}/,
  )
  assert.match(view, /disabled=\{systemSettingsSaving\}/)
  assert.match(view, /尚未保存过界面设置，当前值来自部署默认配置/)
  assert.match(view, /title="保存失败"/)

  const loadCall = mainSource.indexOf('systemSettingsApi.get(')
  const loadGuard = mainSource.lastIndexOf(
    'if (!shouldLoadSettingsUsers({ page, tokenPresent, identity }))',
    loadCall,
  )
  assert.ok(loadGuard >= 0 && loadCall > loadGuard)
  assert.ok(loadCall - loadGuard < 1600)

  const saveStart = mainSource.indexOf('  async function saveScenarioReviewSeparation(')
  const saveEnd = mainSource.indexOf('  async function reloadGenerationTemplates()', saveStart)
  assert.ok(saveStart >= 0 && saveEnd > saveStart)
  const save = mainSource.slice(saveStart, saveEnd)
  const permissionGuard = save.indexOf("resolveSettingsAccess(identity) !== 'granted'")
  const updateCall = save.indexOf('systemSettingsApi.update(')
  assert.ok(permissionGuard >= 0 && updateCall > permissionGuard)
})
