// Display-only helpers for account scopes and account identifiers. They mirror
// the role semantics used by the workspace (data_admin and system_admin are
// unrestricted) without changing any authorization decision or API payload.

export const FULL_SCOPE_ROLE_LABELS = [
  ['system_admin', '系统管理员'],
  ['data_admin', '数据管理员'],
]

function safeRoleList(roles) {
  return Array.isArray(roles) ? roles.filter((role) => typeof role === 'string') : []
}

export function fullScopeRoleLabel(roles) {
  const safeRoles = safeRoleList(roles)
  for (const [role, label] of FULL_SCOPE_ROLE_LABELS) {
    if (safeRoles.includes(role)) return label
  }
  return ''
}

export function describeScopeAssignment(roles, scopeIds) {
  const fullScopeLabel = fullScopeRoleLabel(roles)
  if (fullScopeLabel) return `全部范围（${fullScopeLabel}）`
  const values = Array.isArray(scopeIds)
    ? scopeIds.filter((value) => typeof value === 'string' && value.trim() !== '')
    : []
  return values.length ? values.join(' · ') : '未分配'
}

export function shortenAccountId(value, { head = 8, tail = 4 } = {}) {
  const accountId = typeof value === 'string' ? value.trim() : ''
  if (!accountId) return ''
  const headLength = Number.isInteger(head) && head > 0 ? head : 8
  const tailLength = Number.isInteger(tail) && tail > 0 ? tail : 4
  if (accountId.length <= headLength + tailLength + 1) return accountId
  return `${accountId.slice(0, headLength)}…${accountId.slice(-tailLength)}`
}

export async function copyAccountId(
  userId,
  clipboard = globalThis.navigator?.clipboard,
) {
  const accountId = typeof userId === 'string' ? userId.trim() : ''
  if (!accountId) throw new Error('缺少可复制的账户 ID。')
  if (!clipboard || typeof clipboard.writeText !== 'function') {
    throw new Error('当前环境不支持剪贴板写入。')
  }
  await clipboard.writeText(accountId)
}
