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
})
