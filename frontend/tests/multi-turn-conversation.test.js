import assert from 'node:assert/strict'
import test from 'node:test'
import {
  describeConversationHeader,
  describeConversationTurn,
} from '../src/multi-turn-conversation.js'

test('describes ordered multi-turn tool traces without inventing sources', () => {
  assert.deepEqual(describeConversationHeader(null), { status: 'unavailable', lines: [] })
  const header = describeConversationHeader({
    schema_version: 'conversation.multi-turn.v1',
    include_think: true,
    decision_chain_id: 'chain-1',
    decision_chain_version: 2,
    scenario_chain_pair_id: 'pair-1',
    tools: [{ name: 'lookup', schema_version: 'lookup.v1' }],
    steps: [
      { step_id: 'ask', kind: 'assistant' },
      { step_id: 'lookup', kind: 'tool_call' },
    ],
    turns: [{ turn_index: 0, role: 'user' }, { turn_index: 1, role: 'assistant' }],
  })
  assert.equal(header.status, 'available')
  assert.match(header.lines.join('\n'), /conversation\.multi-turn\.v1/)
  assert.match(header.lines.join('\n'), /lookup vlookup\.v1/)
  assert.match(header.lines.join('\n'), /ask\(assistant\) → lookup\(tool_call\)/)
  assert.match(header.lines.join('\n'), /chain-1 v2/)
  assert.match(header.lines.join('\n'), /pair-1/)
  assert.match(header.lines.join('\n'), /澄清\/需求确认开关：未记录/)
  const enabledHeader = describeConversationHeader({
    schema_version: 'conversation.multi-turn.v1',
    include_think: false,
    clarification_enabled: true,
    turns: [{ turn_index: 0, role: 'user' }, { turn_index: 1, role: 'assistant' }],
  })
  assert.match(enabledHeader.lines.join('\n'), /澄清\/需求确认开关：启用/)

  const call = describeConversationTurn({
    turn_index: 2,
    role: 'assistant',
    step_id: 'lookup',
    decision_chain_step_ids: ['step-2'],
    tool_calls: [{
      tool_call_id: 'call-0',
      tool_name: 'lookup',
      schema_version: 'lookup.v1',
      arguments: { query: 'A' },
      call_index: 0,
    }],
  })
  assert.equal(call.heading, '#2 助手 assistant · 步骤 lookup')
  assert.equal(call.toolCalls[0].label, '工具调用 #0 · lookup · schema lookup.v1')
  assert.match(call.toolCalls[0].arguments, /"query":"A"/)
  assert.match(call.lines.join('\n'), /关联决策链步骤：step-2/)

  const result = describeConversationTurn({
    turn_index: 3,
    role: 'tool',
    tool_call_id: 'call-0',
    tool_name: 'lookup',
    tool_result_source: { kind: 'controlled_simulation', source_ref: 'fixture-1' },
  })
  assert.equal(result.toolResult.sourceAvailable, true)
  assert.match(result.toolResult.label, /受控模拟/)
  assert.match(result.toolResult.label, /fixture-1/)

  const missingSource = describeConversationTurn({
    turn_index: 4,
    role: 'tool',
    tool_call_id: 'call-1',
    tool_name: 'lookup',
  })
  assert.equal(missingSource.toolResult.sourceAvailable, false)

  const actualUser = describeConversationTurn({
    turn_index: 2,
    role: 'user',
    question: '东区，时间范围两小时。',
    clarification_trigger_id: 'clarify-scope',
    user_source: {
      kind: 'user_provided',
      source_ref: 'operator:clarification-1',
    },
    clarification: {
      trigger_id: 'clarify-scope',
      kind: 'missing_requirement',
      reason: '缺少作用范围。',
      pending_fields: ['scope', 'time_window'],
      context_update: '后续回答采用用户补充的作用范围。',
    },
  })
  assert.equal(actualUser.userSource.sourceAvailable, true)
  assert.match(actualUser.userSource.label, /实际用户提供/)
  assert.match(actualUser.userSource.label, /operator:clarification-1/)
  assert.doesNotMatch(actualUser.userSource.label, /模型/)
  assert.match(actualUser.lines.join('\n'), /澄清\/确认触发：clarify-scope · 缺失需求/)
  assert.match(actualUser.lines.join('\n'), /待澄清字段：scope、time_window/)
  assert.match(actualUser.lines.join('\n'), /上下文更新：后续回答采用用户补充的作用范围。/)

  const syntheticUser = describeConversationTurn({
    turn_index: 4,
    role: 'user',
    question: '合成确认。',
    user_source: {
      kind: 'synthetic_user_simulator',
      source_ref: 'simulator:fixture-1',
      model_id: 'test-model',
      prompt_version: 'clarification-simulator.v1.digest',
    },
  })
  assert.equal(syntheticUser.userSource.sourceAvailable, true)
  assert.match(syntheticUser.userSource.label, /合成用户模拟器/)
  assert.match(syntheticUser.userSource.label, /模型 test-model/)
  assert.match(syntheticUser.userSource.label, /提示版本 clarification-simulator\.v1\.digest/)

  const scenarioUser = describeConversationTurn({
    turn_index: 5,
    role: 'user',
    question: 'training-area',
    user_source: {
      kind: 'scenario_field',
      source_ref: 'scenario-field:scenario-1:1:abc',
      scenario_field_path: '/initial_situation/area',
    },
  })
  assert.equal(scenarioUser.userSource.sourceAvailable, true)
  assert.match(scenarioUser.userSource.label, /场景字段/)
  assert.match(scenarioUser.userSource.label, /字段 \/initial_situation\/area/)

  const invalidUserSource = describeConversationTurn({
    turn_index: 6,
    role: 'user',
    question: '未标注来源的额外用户回合。',
  })
  assert.equal(invalidUserSource.userSource, null)
})
