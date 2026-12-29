const ROLE_LABELS = {
  system: '系统 system',
  user: '用户 user',
  assistant: '助手 assistant',
  tool: '工具 tool',
}

const TOOL_RESULT_SOURCE_LABELS = {
  user_provided: '用户提供',
  controlled_simulation: '受控模拟',
  approved_read_only: '已批准只读来源',
}

function textValue(value) {
  return typeof value === 'string' ? value : ''
}

function safeJson(value) {
  try {
    return JSON.stringify(value)
  } catch {
    return ''
  }
}

export function describeConversationTurn(turn) {
  if (!turn || typeof turn !== 'object' || Array.isArray(turn)) {
    return { heading: '无效回合', lines: [], toolCalls: [] }
  }
  const role = textValue(turn.role)
  const roleLabel = ROLE_LABELS[role] || (role || '未知角色')
  const index = Number.isInteger(turn.turn_index) ? turn.turn_index : '?'
  const stepSuffix = textValue(turn.step_id) ? ` · 步骤 ${turn.step_id}` : ''
  const heading = `#${index} ${roleLabel}${stepSuffix}`
  const lines = []
  const question = textValue(turn.question)
  const think = textValue(turn.think)
  const answer = textValue(turn.answer)
  const content = textValue(turn.content)
  if (question) lines.push(`问题 / 用户内容：${question}`)
  if (think) lines.push(`think：${think}`)
  if (answer) lines.push(`正文：${answer}`)
  if (content) lines.push(`内容：${content}`)
  const toolCalls = (Array.isArray(turn.tool_calls) ? turn.tool_calls : []).map((call, index) => ({
    key: `${call?.tool_call_id || index}`,
    label: `工具调用 #${call?.call_index ?? index} · ${textValue(call?.tool_name) || '未知工具'} · schema ${textValue(call?.schema_version) || '缺失'}`,
    arguments: safeJson(call?.arguments),
  }))
  let toolResult = null
  if (textValue(turn.tool_call_id)) {
    const source = turn.tool_result_source
    const sourceLabel = TOOL_RESULT_SOURCE_LABELS[source?.kind] || textValue(source?.kind) || '来源缺失'
    const sourceRef = textValue(source?.source_ref)
    toolResult = {
      label: `工具响应 · ${textValue(turn.tool_name) || '未知工具'} · call ${turn.tool_call_id} · 来源：${sourceLabel}${sourceRef ? `（${sourceRef}）` : ''}`,
      sourceAvailable: Boolean(source?.kind && sourceRef),
    }
  }
  const chainSteps = Array.isArray(turn.decision_chain_step_ids)
    ? turn.decision_chain_step_ids
    : []
  if (chainSteps.length) lines.push(`关联决策链步骤：${chainSteps.join('、')}`)
  return { heading, lines, toolCalls, toolResult }
}

export function describeConversationHeader(conversation) {
  if (!conversation || typeof conversation !== 'object') {
    return { status: 'unavailable', lines: [] }
  }
  const turns = Array.isArray(conversation.turns) ? conversation.turns : []
  if (!turns.length) return { status: 'empty', lines: [] }
  const lines = [
    `会话 schema：${textValue(conversation.schema_version) || '未记录'} · 回合数：${turns.length}`,
    `think 策略：${conversation.include_think ? '启用' : '关闭'}`,
  ]
  if (Array.isArray(conversation.tools) && conversation.tools.length) {
    lines.push(`工具 schema：${conversation.tools.map((tool) => `${textValue(tool?.name) || '?'} v${textValue(tool?.schema_version) || '?'}`).join('、')}`)
  }
  if (Array.isArray(conversation.steps) && conversation.steps.length) {
    lines.push(`配置步骤：${conversation.steps.map((step) => `${textValue(step?.step_id) || '?'}(${textValue(step?.kind) || '?'})`).join(' → ')}`)
  }
  if (textValue(conversation.decision_chain_id)) {
    lines.push(`隐式决策链路：${conversation.decision_chain_id} v${conversation.decision_chain_version ?? '?'}`)
  }
  if (textValue(conversation.scenario_chain_pair_id)) {
    lines.push(`链路—场景组合：${conversation.scenario_chain_pair_id}`)
  }
  return { status: 'available', lines }
}
