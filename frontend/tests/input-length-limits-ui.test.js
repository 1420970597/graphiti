import assert from 'node:assert/strict'
import test from 'node:test'
import { mainSource, workspaceSource } from './helpers/app-source.js'

// Source contracts for fields whose limits live in markup rather than in a
// pure helper. The constants and their exact code-point boundaries are covered
// by input-limits.test.js.
test('login, account and scope inputs keep native caps at twice the server limit', () => {
  assert.match(
    workspaceSource,
    /name="username" autoComplete="username" autoFocus required maxLength=\{nativeMaxLength\(USERNAME_MAX_LENGTH\)\}/,
  )
  assert.match(
    workspaceSource,
    /name="password" type="password" autoComplete="current-password" required maxLength=\{nativeMaxLength\(PASSWORD_MAX_LENGTH\)\}/,
  )
  assert.match(
    workspaceSource,
    /name="password" type="password" autoComplete="new-password" minLength=\{PASSWORD_MIN_LENGTH\} maxLength=\{nativeMaxLength\(PASSWORD_MAX_LENGTH\)\}/,
  )
  assert.match(
    workspaceSource,
    /name="corpus_ids"[^>]*maxLength=\{nativeMaxLength\(USER_SCOPE_INPUT_MAX_LENGTH\)\}/,
  )
  assert.match(
    workspaceSource,
    /name="graph_scopes"[^>]*maxLength=\{nativeMaxLength\(USER_SCOPE_INPUT_MAX_LENGTH\)\}/,
  )
  assert.match(workspaceSource, /hint=\{userScopeHint\(\)\}/)
})

test('search inputs are bounded before their text reaches a URL', () => {
  assert.match(workspaceSource, /aria-label="搜索场景模板"[\s\S]*?maxLength=\{nativeMaxLength\(SCENARIO_SEARCH_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /aria-label="搜索文档"[\s\S]*?maxLength=\{nativeMaxLength\(DOCUMENT_SEARCH_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /aria-label="搜索样本"[\s\S]*?maxLength=\{nativeMaxLength\(SAMPLE_SEARCH_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /id="corpus-id"[\s\S]*?maxLength=\{nativeMaxLength\(GRAPH_SCOPE_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /minLength=\{2\} maxLength=\{nativeMaxLength\(GRAPH_SEARCH_QUERY_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /id="graph-entity-filter"[\s\S]*?maxLength=\{nativeMaxLength\(GRAPH_FILTER_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /id="graph-relation-type-filter"[\s\S]*?maxLength=\{nativeMaxLength\(GRAPH_FILTER_MAX_LENGTH\)\}/)
})

test('generation, extraction and scoring fields expose the server caps as guidance', () => {
  assert.match(workspaceSource, /name="coverage_goals"[\s\S]*?maxLength=\{COVERAGE_GOALS_TEXTAREA_MAX_LENGTH\}/)
  assert.match(workspaceSource, /最多 \$\{COVERAGE_GOAL_MAX_ENTRIES\} 项/)
  assert.match(workspaceSource, /maxLength=\{nativeMaxLength\(CANDIDATE_ID_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /maxLength=\{nativeMaxLength\(CANDIDATE_ANSWER_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /maxLength=\{nativeMaxLength\(EXTRACTION_INSTRUCTIONS_MAX_LENGTH\)\}/)
  assert.match(workspaceSource, /hint=\{rubricHint\(\)\}/)
})

test('submit and search handlers enforce the code-point limits before an API call', () => {
  assert.match(
    mainSource,
    /function login\(event\) \{[\s\S]*?textLimitError\(username, \{ label: '用户名', min: 1, max: USERNAME_MAX_LENGTH \}\)[\s\S]*?textLimitError\(password, \{ label: '密码', min: 1, max: PASSWORD_MAX_LENGTH \}\)[\s\S]*?setLoginError\(limitError\)/,
  )
  assert.match(
    mainSource,
    /function changeOwnPassword\(event\) \{[\s\S]*?textLimitError\(newPassword, \{ label: '新密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH \}\)/,
  )
  assert.match(
    mainSource,
    /function saveUser\(event\) \{[\s\S]*?textLimitError\(username, \{ label: '用户名', min: USERNAME_MIN_LENGTH, max: USERNAME_MAX_LENGTH \}\)[\s\S]*?textLimitError\(password, \{ label: '密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH \}\)/,
  )
  assert.match(mainSource, /const candidateLimitError = scoringCandidatesLimitError\(candidates\)/)
  assert.match(
    mainSource,
    /function searchGraph\(event\) \{[\s\S]*?textLimitError\(query, \{ label: '检索主题', max: GRAPH_SEARCH_QUERY_MAX_LENGTH \}\)/,
  )
  assert.match(
    mainSource,
    /function reloadDocuments\(offset = documentPage.offset\) \{[\s\S]*?textLimitError\(search, \{ label: '搜索词', max: DOCUMENT_SEARCH_MAX_LENGTH \}\)/,
  )
  assert.match(
    mainSource,
    /async function loadSamplePage\([\s\S]*?textLimitError\(search, \{ label: '搜索词', max: SAMPLE_SEARCH_MAX_LENGTH \}\)/,
  )
  assert.match(
    mainSource,
    /async function loadScenarios\([\s\S]*?textLimitError\(query, \{ label: '搜索词', max: SCENARIO_SEARCH_MAX_LENGTH \}\)/,
  )
})

test('no affected field keeps a native cap at the code-point limit', () => {
  for (const constant of [
    'USERNAME_MAX_LENGTH',
    'PASSWORD_MAX_LENGTH',
    'USER_SCOPE_INPUT_MAX_LENGTH',
    'RUBRIC_VERSION_MAX_LENGTH',
    'CANDIDATE_ID_MAX_LENGTH',
    'CANDIDATE_ANSWER_MAX_LENGTH',
    'EXTRACTION_INSTRUCTIONS_MAX_LENGTH',
    'GRAPH_SEARCH_QUERY_MAX_LENGTH',
    'GRAPH_SCOPE_MAX_LENGTH',
    'DOCUMENT_SEARCH_MAX_LENGTH',
    'SAMPLE_SEARCH_MAX_LENGTH',
    'SCENARIO_SEARCH_MAX_LENGTH',
  ]) {
    assert.doesNotMatch(workspaceSource, new RegExp(`maxLength=\\{${constant}\\}`))
  }
})
