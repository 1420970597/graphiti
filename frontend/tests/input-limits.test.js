import assert from 'node:assert/strict'
import test from 'node:test'
import {
  CANDIDATE_ANSWER_MAX_LENGTH,
  CANDIDATE_ID_MAX_LENGTH,
  COVERAGE_GOALS_MAX_BYTES,
  GRAPH_SEARCH_QUERY_MAX_LENGTH,
  MAX_REQUEST_PATH_LENGTH,
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  SCENARIO_JSON_MAX_BYTES,
  SCENARIO_JSON_MAX_DEPTH,
  SCENARIO_JSON_MAX_NODES,
  USERNAME_MAX_LENGTH,
  coverageGoalsHint,
  coverageGoalsLimitError,
  extractionProfileLimitError,
  measureJsonValue,
  nativeMaxLength,
  requestPathLengthError,
  rubricLimitError,
  scenarioJsonLimitError,
  scoringCandidatesLimitError,
  textLimitError,
  unicodeLength,
  userScopeLimitError,
  utf8ByteLength,
} from '../src/input-limits.js'

test('counts Unicode code points and UTF-8 bytes like the Python validators', () => {
  assert.equal(unicodeLength('abc'), 3)
  assert.equal(unicodeLength('中文'), 2)
  assert.equal(unicodeLength('😀'), 1)
  assert.equal(utf8ByteLength('abc'), 3)
  assert.equal(utf8ByteLength('中文'), 6)
  assert.equal(utf8ByteLength('😀'), 4)
  assert.equal(utf8ByteLength(''), 0)
})

test('native maxlength caps leave room for astral characters', () => {
  assert.equal(nativeMaxLength(200), 400)
  // Every code point is at most two UTF-16 units, so the native bound equals
  // the worst case at the server limit and never rejects a valid value.
  assert.equal('😀'.repeat(200).length, nativeMaxLength(200))
  assert.ok('😀'.repeat(201).length > nativeMaxLength(200))
  assert.equal('a'.repeat(nativeMaxLength(200)).length, nativeMaxLength(200))
})

test('text limits count code points at the exact server boundary', () => {
  const emoji = '😀'
  assert.equal(textLimitError(emoji.repeat(PASSWORD_MAX_LENGTH), { label: '密码', min: 1, max: PASSWORD_MAX_LENGTH }), '')
  assert.match(
    textLimitError(emoji.repeat(PASSWORD_MAX_LENGTH + 1), { label: '密码', min: 1, max: PASSWORD_MAX_LENGTH }),
    new RegExp(`密码最多 ${PASSWORD_MAX_LENGTH} 个字符，当前 ${PASSWORD_MAX_LENGTH + 1} 个字符`),
  )
  assert.equal(textLimitError(emoji.repeat(PASSWORD_MIN_LENGTH), { label: '新密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH }), '')
  assert.match(
    textLimitError(emoji.repeat(PASSWORD_MIN_LENGTH - 1), { label: '新密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH }),
    new RegExp(`新密码至少 ${PASSWORD_MIN_LENGTH} 个字符，当前 ${PASSWORD_MIN_LENGTH - 1} 个字符`),
  )
  assert.equal(textLimitError(emoji.repeat(USERNAME_MAX_LENGTH), { label: '用户名', min: 1, max: USERNAME_MAX_LENGTH }), '')
  assert.match(
    textLimitError(emoji.repeat(USERNAME_MAX_LENGTH + 1), { label: '用户名', min: 1, max: USERNAME_MAX_LENGTH }),
    new RegExp(`用户名最多 ${USERNAME_MAX_LENGTH}`),
  )
  // A Latin-ending label keeps a space before the Chinese sentence.
  assert.match(textLimitError('x'.repeat(201), { label: '语料库 ID', max: 200 }), /^语料库 ID 最多/)
  assert.equal(textLimitError(emoji.repeat(GRAPH_SEARCH_QUERY_MAX_LENGTH), { label: '检索主题', max: GRAPH_SEARCH_QUERY_MAX_LENGTH }), '')
  assert.match(
    textLimitError(emoji.repeat(GRAPH_SEARCH_QUERY_MAX_LENGTH + 1), { label: '检索主题', max: GRAPH_SEARCH_QUERY_MAX_LENGTH }),
    new RegExp(`检索主题最多 ${GRAPH_SEARCH_QUERY_MAX_LENGTH}`),
  )
})

test('scoring candidates are bounded by code points, not UTF-16 units', () => {
  const emoji = '😀'
  const atLimit = [
    {
      completion_id: emoji.repeat(CANDIDATE_ID_MAX_LENGTH),
      answer: emoji.repeat(CANDIDATE_ANSWER_MAX_LENGTH),
      think: emoji.repeat(CANDIDATE_ANSWER_MAX_LENGTH),
    },
    { completion_id: 'candidate-2', answer: 'answer' },
  ]
  assert.equal(scoringCandidatesLimitError(atLimit), '')
  assert.match(
    scoringCandidatesLimitError([
      atLimit[0],
      { completion_id: emoji.repeat(CANDIDATE_ID_MAX_LENGTH + 1), answer: 'x' },
    ]),
    /候选 2 ID 最多 200/,
  )
  assert.match(
    scoringCandidatesLimitError([
      { completion_id: 'a', answer: emoji.repeat(CANDIDATE_ANSWER_MAX_LENGTH + 1) },
    ]),
    /候选 1 答案最多 50000/,
  )
  assert.match(
    scoringCandidatesLimitError([
      { completion_id: 'a', answer: 'x', think: emoji.repeat(CANDIDATE_ANSWER_MAX_LENGTH + 1) },
    ]),
    /候选 1 think 最多 50000/,
  )
})

test('measures compact JSON bytes, container depth and value count', () => {
  const value = { a: { b: [1, 2] }, note: '中文' }
  const measured = measureJsonValue(value)
  assert.deepEqual(measured, {
    bytes: utf8ByteLength(JSON.stringify(value)),
    depth: 3,
    nodes: 6,
  })
  assert.deepEqual(measureJsonValue({}), { bytes: 2, depth: 1, nodes: 1 })
  assert.deepEqual(measureJsonValue([]), { bytes: 2, depth: 1, nodes: 1 })
  assert.deepEqual(measureJsonValue('x'), { bytes: 3, depth: 0, nodes: 1 })
})

test('bounds coverage goals by count, per-entry length and total UTF-8 bytes', () => {
  assert.equal(coverageGoalsLimitError([]), '')
  assert.equal(coverageGoalsLimitError(Array(30).fill('x'.repeat(2000))), '')
  assert.equal(coverageGoalsLimitError(['😀'.repeat(2000)]), '')
  assert.match(coverageGoalsLimitError(['😀'.repeat(2001)]), /第 1 个覆盖目标/)
  assert.match(coverageGoalsLimitError(Array(31).fill('goal')), /最多 30 项/)
  assert.match(coverageGoalsLimitError(['x'.repeat(2001)]), /第 1 个覆盖目标/)
  assert.match(
    coverageGoalsLimitError(Array(30).fill('中'.repeat(2000))),
    new RegExp(`超过 ${COVERAGE_GOALS_MAX_BYTES} 字节`),
  )
  assert.equal(coverageGoalsLimitError(['', '  ']), '')
  assert.match(coverageGoalsHint('one\ntwo'), /当前 2\/30 项/)
})

test('bounds the rubric JSON with the server byte, depth and node caps', () => {
  assert.equal(rubricLimitError({
    version: 'rubric.v1',
    dimensions: { evidence: 'uses evidence' },
    weights: { evidence: 1 },
  }), '')
  assert.equal(rubricLimitError({ version: '😀'.repeat(100) }), '')
  assert.match(rubricLimitError({ version: '😀'.repeat(101) }), /最多 100 字符/)
  assert.match(rubricLimitError({ version: 'v'.repeat(101) }), /最多 100 字符/)
  assert.match(
    rubricLimitError({ version: 'rubric.v1', dimensions: { evidence: 'x'.repeat(70_000) } }),
    /超过 65536 字节/,
  )
  assert.match(
    rubricLimitError({ version: 'rubric.v1', weights: { a: { b: { c: { d: { e: { f: 1 } } } } } } }),
    /嵌套 7 层/,
  )
  // 5000 tiny entries stay under 64 KiB while pushing the value count past 5000.
  const manyDimensions = Object.fromEntries(
    Array.from({ length: 5_000 }, (_, index) => [`k${index}`, []]),
  )
  assert.match(rubricLimitError({ version: 'rubric.v1', dimensions: manyDimensions }), /个值/)
})

test('bounds scenario JSON with early depth, node, and UTF-8 byte checks', () => {
  assert.equal(scenarioJsonLimitError({ note: '中文' }), '')
  assert.match(
    scenarioJsonLimitError({ text: 'x'.repeat(SCENARIO_JSON_MAX_BYTES) }),
    /超过 262144 字节/,
  )
  let deep = 'leaf'
  for (let index = 0; index < 5_000; index += 1) deep = { nested: deep }
  assert.match(scenarioJsonLimitError(deep), new RegExp(`嵌套超过 ${SCENARIO_JSON_MAX_DEPTH} 层`))
  const hugeArray = Array(SCENARIO_JSON_MAX_NODES).fill(0)
  assert.match(scenarioJsonLimitError(hugeArray), /个值/)
  assert.match(scenarioJsonLimitError(Array(200_000).fill('x'), { maxBytes: 10 * 1024 * 1024 }), /个值/)
  assert.match(scenarioJsonLimitError({ bad: Number.NaN }), /有限数字/)
})

test('bounds user scope assignments by entry count and entry length', () => {
  assert.equal(userScopeLimitError('语料范围 ID ', null), '')
  assert.equal(userScopeLimitError('语料范围 ID ', Array(100).fill('a'.repeat(200))), '')
  assert.equal(userScopeLimitError('语料范围 ID ', ['😀'.repeat(200)]), '')
  assert.match(userScopeLimitError('语料范围 ID ', Array(101).fill('a')), /最多 100 个/)
  assert.match(userScopeLimitError('图谱范围 ID ', ['a'.repeat(201)]), /每个最多 200 字符/)
  assert.match(userScopeLimitError('图谱范围 ID ', ['😀'.repeat(201)]), /每个最多 200 字符/)
})

test('bounds extraction profile structure without echoing oversized values', () => {
  const minimal = {
    entities: [],
    edges: [],
    edge_type_map: [],
    custom_extraction_instructions: 'Extract stated facts.',
  }
  assert.equal(extractionProfileLimitError(minimal), '')
  assert.equal(
    extractionProfileLimitError({ ...minimal, custom_extraction_instructions: '😀'.repeat(8000) }),
    '',
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, custom_extraction_instructions: '😀'.repeat(8001) }),
    /抽取指令最多 8000 字符/,
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, entities: Array(65).fill({ name: 'A' }) }),
    /实体类型最多 64 个/,
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, edges: Array(65).fill({ name: 'A' }) }),
    /关系类型最多 64 个/,
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, edge_type_map: Array(257).fill({}) }),
    /端点关系映射最多 256 条/,
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, custom_extraction_instructions: 'x'.repeat(8001) }),
    /抽取指令最多 8000 字符/,
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, entities: [{ name: 'n'.repeat(65) }] }),
    /实体类型名最多 64 字符/,
  )
  assert.match(
    extractionProfileLimitError({ ...minimal, entities: [{ name: 'A', properties: Array(65).fill({ name: 'p' }) }] }),
    /最多 64 个属性/,
  )
})

test('refuses request targets longer than the nginx request-line budget', () => {
  assert.equal(requestPathLengthError('/api/v1/graph/search?' + 'a'.repeat(MAX_REQUEST_PATH_LENGTH - 21)), '')
  const error = requestPathLengthError('a'.repeat(MAX_REQUEST_PATH_LENGTH + 1))
  assert.match(error, /请求地址过长/)
  assert.match(error, new RegExp(String(MAX_REQUEST_PATH_LENGTH)))
  assert.match(error, /请缩短搜索词或筛选条件/)
})
