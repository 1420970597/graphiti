// Toast policy for workspace notifications. Severity is set explicitly by the
// code that produced the notification, never derived from the message text.
export const WORKSPACE_TOAST_AUTO_DISMISS_MS = 3200

const TRANSIENT_VARIANTS = new Set(['success', 'info'])

export function workspaceToastAutoDismissMs(toast) {
  if (!toast) return null
  return TRANSIENT_VARIANTS.has(toast.variant) ? WORKSPACE_TOAST_AUTO_DISMISS_MS : null
}

export function dismissWorkspaceToast(current, id) {
  return current?.id === id ? null : current
}

export function isAssertiveWorkspaceToast(toast) {
  return toast?.variant === 'danger'
}

export function workspaceToastTitle(variant) {
  if (variant === 'success') return '操作完成'
  if (variant === 'danger') return '操作未完成'
  if (variant === 'warning') return '需要注意'
  return '提示'
}
