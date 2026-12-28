export const NEW_USER_DEFAULT_ROLES = Object.freeze(['read_only'])

export function newUserDialogRoles() {
  return [...NEW_USER_DEFAULT_ROLES]
}

export function userRoleValidationError(roles) {
  return Array.isArray(roles) && roles.length ? '' : '请选择至少一个角色。'
}
