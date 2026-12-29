// Toast policy for workspace notifications. Severity is set explicitly by the
// code that produced the notification, never derived from the message text.
export const WORKSPACE_TOAST_AUTO_DISMISS_MS = 3200
export const WORKSPACE_TOAST_LIMIT = 3

const TRANSIENT_VARIANTS = new Set(['success', 'info'])

function workspaceToastPriority(toast) {
  if (toast?.variant === 'danger') return 3
  if (TRANSIENT_VARIANTS.has(toast?.variant)) return 1
  return 2
}

function normalizeWorkspaceToasts(current) {
  if (Array.isArray(current)) return current
  if (current) return [current]
  return []
}

function lowestPriorityToastIndex(queue) {
  let victimIndex = 0
  let victimPriority = workspaceToastPriority(queue[0])
  for (let index = 1; index < queue.length; index += 1) {
    const priority = workspaceToastPriority(queue[index])
    if (priority < victimPriority) {
      victimIndex = index
      victimPriority = priority
    }
  }
  return victimIndex
}

function boundedWorkspaceToasts(current, limit) {
  let queue = normalizeWorkspaceToasts(current)
  if (queue.length <= limit) return queue
  queue = [...queue]
  while (queue.length > limit) {
    queue.splice(lowestPriorityToastIndex(queue), 1)
  }
  return queue
}

export function workspaceToastAutoDismissMs(toast) {
  if (!toast) return null
  return TRANSIENT_VARIANTS.has(toast.variant) ? WORKSPACE_TOAST_AUTO_DISMISS_MS : null
}

export function enqueueWorkspaceToast(current, toast, limit = WORKSPACE_TOAST_LIMIT) {
  const max = Number.isSafeInteger(limit) && limit > 0 ? limit : WORKSPACE_TOAST_LIMIT
  const queue = boundedWorkspaceToasts(current, max)
  if (!toast) return queue
  if (queue.length < max) return [...queue, toast]

  const incomingPriority = workspaceToastPriority(toast)
  const victimIndex = lowestPriorityToastIndex(queue)
  if (incomingPriority < workspaceToastPriority(queue[victimIndex])) return queue

  // At the limit, evict the oldest lowest-priority notice. Transient
  // success/info notices therefore never displace unread warnings or danger,
  // while a new danger still replaces the oldest lower-priority entry and is
  // retained predictably; among equal priorities the newest notice wins.
  const next = [...queue]
  next.splice(victimIndex, 1)
  next.push(toast)
  return next
}

export function dismissWorkspaceToast(current, id) {
  if (Array.isArray(current)) {
    const next = current.filter((toast) => toast?.id !== id)
    return next.length === current.length ? current : next
  }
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
