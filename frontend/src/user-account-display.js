export const GLOBAL_SCOPE_LABEL = '全部范围（系统管理员）'
export const UNASSIGNED_SCOPE_LABEL = '未分配'
export const USER_ID_PREVIEW_LENGTH = 8

// Scope authorization stays server-side: this only explains what an empty
// assignment means for the role that already has unrestricted access.
export function describeUserScope(scopes, roles = []) {
  const values = (Array.isArray(scopes) ? scopes : [])
    .map((scope) => String(scope ?? '').trim())
    .filter(Boolean)
  if (values.length) return values.join(' · ')
  return Array.isArray(roles) && roles.includes('system_admin')
    ? GLOBAL_SCOPE_LABEL
    : UNASSIGNED_SCOPE_LABEL
}

export function compactUserId(userId) {
  const value = String(userId ?? '').trim()
  return value.length > USER_ID_PREVIEW_LENGTH
    ? `${value.slice(0, USER_ID_PREVIEW_LENGTH)}…`
    : value
}
