import assert from 'node:assert/strict'
import test from 'node:test'
import { workspaceSource } from './helpers/app-source.js'

// Source contracts for fields whose limits live in markup rather than in a
// pure helper. The constants themselves are covered by input-limits.test.js.
test('login, account and scope inputs carry the server-aligned length caps', () => {
  assert.match(
    workspaceSource,
    /name="username" autoComplete="username" autoFocus required maxLength=\{LOGIN_USERNAME_MAX_LENGTH\}/,
  )
  assert.match(
    workspaceSource,
    /name="password" type="password" autoComplete="current-password" required maxLength=\{PASSWORD_MAX_LENGTH\}/,
  )
  assert.match(
    workspaceSource,
    /name="password" type="password" autoComplete="new-password" minLength=\{PASSWORD_MIN_LENGTH\} maxLength=\{PASSWORD_MAX_LENGTH\}/,
  )
  assert.match(
    workspaceSource,
    /name="corpus_ids"[^>]*maxLength=\{USER_SCOPE_INPUT_MAX_LENGTH\}/,
  )
  assert.match(
    workspaceSource,
    /name="graph_scopes"[^>]*maxLength=\{USER_SCOPE_INPUT_MAX_LENGTH\}/,
  )
  assert.match(workspaceSource, /hint=\{userScopeHint\(\)\}/)
})

test('search inputs are bounded before their text reaches a URL', () => {
  assert.match(workspaceSource, /aria-label="搜索场景模板"[\s\S]*?maxLength=\{SCENARIO_SEARCH_MAX_LENGTH\}/)
  assert.match(workspaceSource, /aria-label="搜索文档"[\s\S]*?maxLength=\{DOCUMENT_SEARCH_MAX_LENGTH\}/)
  assert.match(workspaceSource, /aria-label="搜索样本"[\s\S]*?maxLength=\{SAMPLE_SEARCH_MAX_LENGTH\}/)
  assert.match(workspaceSource, /id="corpus-id"[\s\S]*?maxLength=\{GRAPH_SCOPE_MAX_LENGTH\}/)
  assert.match(workspaceSource, /minLength=\{2\} maxLength=\{GRAPH_SEARCH_QUERY_MAX_LENGTH\}/)
})

test('generation and scoring fields expose the server caps as guidance', () => {
  assert.match(workspaceSource, /name="coverage_goals"[\s\S]*?maxLength=\{COVERAGE_GOALS_TEXTAREA_MAX_LENGTH\}/)
  assert.match(workspaceSource, /最多 \$\{COVERAGE_GOAL_MAX_ENTRIES\} 项/)
  assert.match(workspaceSource, /maxLength=\{CANDIDATE_ID_MAX_LENGTH\}/)
  assert.match(workspaceSource, /hint=\{rubricHint\(\)\}/)
})
