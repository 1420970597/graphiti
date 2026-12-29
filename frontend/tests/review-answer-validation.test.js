import test from 'node:test'
import assert from 'node:assert/strict'

import {
  ANSWER_VALIDATION_NEEDS_REVIEW,
  ANSWER_VALIDATION_UNRECORDED,
  ANSWER_VALIDATION_UNAVAILABLE,
  ANSWER_VALIDATION_VERSION,
  resolveReviewAnswerValidation,
} from '../src/review-answer-validation.js'

function validation(overrides = {}) {
  return {
    version: ANSWER_VALIDATION_VERSION,
    status: 'passed',
    issues: [],
    template: {
      version: 'answer-v1',
      sha256: 'a'.repeat(64),
      contract: {
        required_sections: ['结论'],
        citations_required: true,
        requires_json: false,
      },
    },
    citations: {
      required: true,
      valid: true,
      source_keys: ['graph_edge:edge-1', 'scenario_field:field-1'],
      items: [
        {
          marker: '[graph_edge:edge-1]',
          claim: '结论：事实引用 [graph_edge:edge-1]',
          kind: 'evidence_key',
          valid: true,
          source_key: 'graph_edge:edge-1',
          evidence_kind: 'graph_edge',
          source_id: 'edge-1',
          document_id: 'book-1',
          source_title: 'Public book',
          page_start: 8,
          page_end: 8,
        },
        {
          marker: 'field_path=/area',
          claim: '结论：态势字段',
          kind: 'scenario_field',
          valid: false,
          field_path: '/area',
          error: 'answer citation references unknown scenario field: /area',
        },
      ],
    },
    evidence_support: {
      status: 'unsupported',
      unsupported_claim_count: 1,
    },
    scenario_binding: {
      scenario_id: 'scenario-1',
      scenario_version: '2',
      scenario_snapshot_id: 'scenario-1:2',
      scenario_evidence_version: 'snapshot-fields.v2',
    },
    ...overrides,
  }
}

function sample(answerValidation = validation()) {
  return {
    sample_id: 'sample-1',
    metadata: {
      include_think: true,
      answer_validation_version: ANSWER_VALIDATION_VERSION,
      answer_validation: answerValidation,
    },
  }
}

test('legacy samples without answer validation metadata are shown as unrecorded', () => {
  const result = resolveReviewAnswerValidation({ metadata: { include_think: true } })

  assert.equal(result.status, 'unrecorded')
  assert.equal(ANSWER_VALIDATION_UNRECORDED, '未记录逐条引用校验（历史样本）。')
  assert.deepEqual(result.citations, [])
})

test('recorded validation exposes issues and per-citation page and field sources', () => {
  const result = resolveReviewAnswerValidation(
    sample(validation({ status: 'needs_review', issues: [
      { code: 'template_section_missing', message: 'missing section', retryable: true },
    ] })),
  )

  assert.equal(result.status, 'recorded')
  assert.equal(result.validationStatus, 'needs_review')
  assert.equal(result.statusLabel, ANSWER_VALIDATION_NEEDS_REVIEW)
  assert.equal(result.issues.length, 1)
  assert.equal(result.template.version, 'answer-v1')
  assert.equal(result.scenarioBinding.snapshotId, 'scenario-1:2')
  assert.equal(result.citationsRequired, true)
  assert.equal(result.citations.length, 2)
  assert.equal(result.citations[0].sourceKey, 'graph_edge:edge-1')
  assert.equal(result.citations[0].pageStart, 8)
  assert.equal(result.citations[1].fieldPath, '/area')
  assert.equal(result.citations[1].valid, false)
  assert.match(result.citations[1].error, /unknown scenario field/)
  assert.equal(result.support.unsupportedClaimCount, 1)
})

test('malformed or inconsistent validation metadata is unavailable instead of guessed', () => {
  const unavailableCases = [
    ['marker', { metadata: { answer_validation_version: ANSWER_VALIDATION_VERSION } }],
    [
      'version',
      {
        metadata: {
          answer_validation_version: 'answer-validation.v999',
          answer_validation: validation(),
        },
      },
    ],
    [
      'shape',
      sample({ ...validation(), citations: { items: 'not-a-list' } }),
    ],
    ['status', sample({ ...validation(), status: 'unknown' })],
    [
      'consistency',
      sample({ ...validation(), status: 'passed', issues: [
        { code: 'citation_invalid', message: 'bad', retryable: true },
      ] }),
    ],
  ]

  assert.equal(
    ANSWER_VALIDATION_UNAVAILABLE,
    '逐条引用校验元数据不可用：记录与当前样本不一致。',
  )
  for (const [problem, value] of unavailableCases) {
    const result = resolveReviewAnswerValidation(value)
    assert.equal(result.status, 'unavailable', problem)
    assert.equal(result.problem, problem)
    assert.deepEqual(result.citations, [])
  }
})
