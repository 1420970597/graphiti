import assert from 'node:assert/strict'
import test from 'node:test'
import {
  canonicalRequestValue,
  stableIdempotencyKey,
} from '../src/idempotency-key.js'

test('canonical request values ignore object key order but preserve array order', () => {
  const first = canonicalRequestValue({
    b: 1,
    a: { y: true, x: [2, 1] },
  })
  const second = canonicalRequestValue({
    a: { x: [2, 1], y: true },
    b: 1,
  })
  assert.equal(first, second)
  assert.notEqual(
    canonicalRequestValue({ a: [1, 2] }),
    canonicalRequestValue({ a: [2, 1] }),
  )
})

test('the same form payload gets the same bounded idempotency key', () => {
  const payload = {
    scenario: {
      template_id: 'synthetic-template',
      template_version: 3,
      graph_scope: 'synthetic-scope',
      input_parameters: { b: 2, a: 1 },
      overrides: { description: 'Synthetic instance' },
    },
    generation: {
      question_count: 5,
      coverage_goals: ['Synthetic goal'],
      include_think: true,
    },
  }
  const reordered = {
    generation: {
      include_think: true,
      coverage_goals: ['Synthetic goal'],
      question_count: 5,
    },
    scenario: {
      overrides: { description: 'Synthetic instance' },
      input_parameters: { a: 1, b: 2 },
      graph_scope: 'synthetic-scope',
      template_version: 3,
      template_id: 'synthetic-template',
    },
  }

  const first = stableIdempotencyKey('generation-task', payload)
  const second = stableIdempotencyKey('generation-task', reordered)
  assert.equal(first, second)
  assert.ok(first.length <= 200)
  assert.match(first, /^generation-task:[0-9a-f]{16}$/)

  const changed = stableIdempotencyKey('generation-task', {
    ...payload,
    generation: { ...payload.generation, question_count: 6 },
  })
  assert.notEqual(first, changed)
})

test('long prefixes are sanitized and bounded for the server header limit', () => {
  const key = stableIdempotencyKey(`prefix ${'x'.repeat(300)}`, { path: '/a b' })
  assert.ok(key.length <= 200)
  assert.match(key, /^prefix_x+:[0-9a-f]{16}$/)
})
