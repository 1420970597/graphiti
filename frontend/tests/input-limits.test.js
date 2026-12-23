import assert from 'node:assert/strict'
import test from 'node:test'
import {
  COVERAGE_GOALS_MAX_BYTES,
  MAX_REQUEST_PATH_LENGTH,
  coverageGoalsHint,
  coverageGoalsLimitError,
  extractionProfileLimitError,
  measureJsonValue,
  requestPathLengthError,
  rubricLimitError,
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

test('bounds user scope assignments by entry count and entry length', () => {
  assert.equal(userScopeLimitError('语料范围 ID ', null), '')
  assert.equal(userScopeLimitError('语料范围 ID ', Array(100).fill('a'.repeat(200))), '')
  assert.match(userScopeLimitError('语料范围 ID ', Array(101).fill('a')), /最多 100 个/)
  assert.match(userScopeLimitError('图谱范围 ID ', ['a'.repeat(201)]), /每个最多 200 字符/)
})

test('bounds extraction profile structure without echoing oversized values', () => {
  const minimal = {
    entities: [],
    edges: [],
    edge_type_map: [],
    custom_extraction_instructions: 'Extract stated facts.',
  }
  assert.equal(extractionProfileLimitError(minimal), '')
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
