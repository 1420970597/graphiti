import test from 'node:test'
import assert from 'node:assert/strict'

import { resolveReviewStageEvidence } from '../src/review-stage-evidence.js'

function reference(kind, sourceId, extra = {}) {
  return {
    kind,
    source_id: sourceId,
    excerpt: `${kind} ${sourceId} excerpt`,
    ...extra,
  }
}

function stageRecord(stage, sourceKeys, extra = {}) {
  return {
    prompt_version: `${stage}.v1`,
    source_keys: sourceKeys,
    source_sha256: 'a'.repeat(64),
    ...extra,
  }
}

function baseSample({ includeThink = true } = {}) {
  return {
    sample_id: 'sample-1',
    question: 'Synthetic question?',
    think: includeThink ? 'Synthetic think.' : null,
    answer: 'Synthetic answer.',
    evidence: [reference('graph_edge', 'edge-a'), reference('episode', 'episode-b')],
    provenance: {
      model_id: 'generation-model',
      prompt_version: 'question.v1;answer.v1',
      generation_stages: {
        question: { model_id: 'model-q', prompt_version: 'question.v1', parameters: {} },
        ...(includeThink
          ? { think: { model_id: 'model-t', prompt_version: 'think.v1', parameters: {} } }
          : {}),
        answer: { model_id: 'model-a', prompt_version: 'answer.v1', parameters: {} },
      },
    },
    metadata: {
      include_think: includeThink,
      ...(includeThink ? { think_template_version: 'think-template-1' } : {}),
      answer_template_version: 'answer-template-1',
    },
  }
}

function recordedSample({ includeThink = true, stageSources } = {}) {
  const sample = baseSample({ includeThink })
  sample.metadata.stage_sources_version = 'stage-sources.v1'
  sample.metadata.stage_sources = stageSources ?? {
    question: stageRecord('question', ['graph_edge:edge-a', 'episode:episode-b'], {
      goal: '关系识别',
      budget: 2,
    }),
    ...(includeThink ? { think: stageRecord('think', ['graph_edge:edge-a']) } : {}),
    answer: stageRecord('answer', ['graph_edge:edge-a']),
  }
  return sample
}

test('joins each stage in its recorded order instead of the flat evidence order', () => {
  const sample = recordedSample({
    stageSources: {
      question: stageRecord('question', ['episode:episode-b', 'graph_edge:edge-a'], { goal: '关系识别', budget: 2 }),
      think: stageRecord('think', ['graph_edge:edge-a']),
      answer: stageRecord('answer', ['graph_edge:edge-a']),
    },
  })

  const result = resolveReviewStageEvidence(sample)

  assert.equal(result.status, 'recorded')
  assert.deepEqual(result.stages.map((stage) => stage.stage), ['question', 'think', 'answer'])
  assert.deepEqual(
    result.stages[0].sources.map((source) => source.key),
    ['episode:episode-b', 'graph_edge:edge-a'],
  )
  assert.deepEqual(
    result.stages[0].sources.map((source) => source.ref.source_id),
    ['episode-b', 'edge-a'],
  )
  assert.deepEqual(result.stages[0].sources.map((source) => source.ref.kind), ['episode', 'graph_edge'])
})

test('keeps colons inside source ids and the same id distinct across kinds', () => {
  const sample = recordedSample({
    stageSources: {
      question: stageRecord(
        'question',
        ['graph_edge:shared', 'episode:shared', 'graph_edge:edge:42'],
        { goal: '关系识别', budget: 1 },
      ),
      think: stageRecord('think', ['graph_edge:edge:42']),
      answer: stageRecord('answer', ['graph_edge:edge:42']),
    },
  })
  sample.evidence = [
    reference('episode', 'shared'),
    reference('graph_edge', 'shared'),
    reference('graph_edge', 'edge:42'),
  ]

  const result = resolveReviewStageEvidence(sample)

  assert.equal(result.status, 'recorded')
  assert.deepEqual(
    result.stages[0].sources.map((source) => [source.key, source.ref.kind, source.ref.source_id]),
    [
      ['graph_edge:shared', 'graph_edge', 'shared'],
      ['episode:shared', 'episode', 'shared'],
      ['graph_edge:edge:42', 'graph_edge', 'edge:42'],
    ],
  )
})

test('hides the think stage when the recorded policy disabled it', () => {
  const sample = recordedSample({ includeThink: false })
  sample.metadata.think_template_version = 'legacy-think-template'
  sample.think = 'Legacy think text must stay hidden.'

  const result = resolveReviewStageEvidence(sample)

  assert.equal(result.status, 'recorded')
  assert.deepEqual(result.stages.map((stage) => stage.stage), ['question', 'answer'])
  assert.ok(result.stages.every((stage) => !stage.versionLine.includes('think-template')))
})

test('reports a legacy sample without the stage source marker as unrecorded', () => {
  const result = resolveReviewStageEvidence(baseSample())

  assert.equal(result.status, 'unrecorded')
  assert.deepEqual(result.stages, [])
})

test('shows the recorded model, prompt, and template versions when present', () => {
  const result = resolveReviewStageEvidence(recordedSample())

  assert.equal(result.status, 'recorded')
  assert.equal(result.stages[0].versionLine, '模型 model-q · 提示 question.v1')
  assert.equal(
    result.stages[1].versionLine,
    '模型 model-t · 提示 think.v1 · 模板 think-template-1',
  )
  assert.equal(
    result.stages[2].versionLine,
    '模型 model-a · 提示 answer.v1 · 模板 answer-template-1',
  )
})

test('omits model and template versions that the sample did not record', () => {
  const sample = recordedSample()
  sample.provenance.generation_stages = {}
  sample.metadata.answer_template_version = '   '

  const result = resolveReviewStageEvidence(sample)

  assert.equal(result.status, 'recorded')
  assert.equal(result.stages[0].versionLine, '提示 question.v1')
  assert.equal(result.stages[2].versionLine, '提示 answer.v1')
})

const unavailableCases = [
  {
    name: 'an incomplete marker',
    problem: 'marker',
    mutate(sample) { delete sample.metadata.stage_sources_version },
  },
  {
    name: 'an unknown stage-sources version',
    problem: 'version',
    mutate(sample) { sample.metadata.stage_sources_version = 'stage-sources.v2' },
  },
  {
    name: 'a non-object stage_sources payload',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources = 'not-an-object' },
  },
  {
    name: 'a missing include_think policy',
    problem: 'shape',
    mutate(sample) { delete sample.metadata.include_think },
  },
  {
    name: 'a missing think stage while think is enabled',
    problem: 'shape',
    mutate(sample) { delete sample.metadata.stage_sources.think },
  },
  {
    name: 'a think stage while think is disabled',
    problem: 'shape',
    mutate(sample) { sample.metadata.include_think = false },
  },
  {
    name: 'a stage record with an unexpected field',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources.answer.extra = 'not-allowed' },
  },
  {
    name: 'a stage record without a source list',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources.answer.source_keys = [] },
  },
  {
    name: 'a stage record with a non-string source key',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources.answer.source_keys = [42] },
  },
  {
    name: 'a stage record with a blank prompt version',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources.answer.prompt_version = '   ' },
  },
  {
    name: 'a stage record with a conflicting generation prompt version',
    problem: 'version',
    mutate(sample) { sample.provenance.generation_stages.question.prompt_version = 'question.other' },
  },
  {
    name: 'a stage record with a malformed source digest',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources.question.source_sha256 = 'recorded' },
  },
  {
    name: 'think and answer source digests that disagree',
    problem: 'think-answer',
    mutate(sample) { sample.metadata.stage_sources.think.source_sha256 = 'b'.repeat(64) },
  },
  {
    name: 'a question stage without its coverage goal',
    problem: 'shape',
    mutate(sample) { delete sample.metadata.stage_sources.question.goal },
  },
  {
    name: 'a question stage with an invalid budget',
    problem: 'shape',
    mutate(sample) { sample.metadata.stage_sources.question.budget = 0 },
  },
  {
    name: 'a source key that is not declared graph evidence',
    problem: 'membership',
    mutate(sample) { sample.metadata.stage_sources.answer.source_keys = ['graph_edge:missing'] },
  },
  {
    name: 'a source key that points at a scenario field',
    problem: 'membership',
    mutate(sample) {
      sample.evidence.push(reference('scenario_field', 'field-1', { field_path: 'force.level' }))
      sample.metadata.stage_sources.answer.source_keys = ['scenario_field:field-1']
    },
  },
  {
    name: 'duplicate source keys inside one stage',
    problem: 'duplicate',
    mutate(sample) {
      sample.metadata.stage_sources.answer.source_keys = [
        'graph_edge:edge-a',
        'graph_edge:edge-a',
      ]
    },
  },
  {
    name: 'duplicate graph evidence keys',
    problem: 'duplicate',
    mutate(sample) { sample.evidence.push(reference('graph_edge', 'edge-a')) },
  },
  {
    name: 'graph evidence omitted by all stages',
    problem: 'membership',
    mutate(sample) { sample.evidence.push(reference('episode', 'unreferenced')) },
  },
  {
    name: 'think and answer source mismatches',
    problem: 'think-answer',
    mutate(sample) {
      sample.metadata.stage_sources.think.source_keys = ['episode:episode-b']
    },
  },
  {
    name: 'different think and answer keys with the same newline-joined text',
    problem: 'think-answer',
    mutate(sample) {
      const combined = 'edge-a\nepisode:episode-b'
      sample.evidence.push(reference('graph_edge', combined))
      sample.metadata.stage_sources.think.source_keys = ['graph_edge:edge-a', 'episode:episode-b']
      sample.metadata.stage_sources.answer.source_keys = [`graph_edge:${combined}`]
    },
  },
]

for (const { name, problem, mutate } of unavailableCases) {
  test(`reports ${name} as unavailable without a partial stage list`, () => {
    const sample = structuredClone(recordedSample())
    mutate(sample)

    const result = resolveReviewStageEvidence(sample)

    assert.equal(result.status, 'unavailable')
    assert.equal(result.problem, problem)
    assert.deepEqual(result.stages, [])
  })
}
