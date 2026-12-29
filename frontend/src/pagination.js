// Bounded list paging shared by the workspace tables.
//
// The UI asks the server for one page at a time. A request is identified by the
// session, filter, and offset that started it, so a late response for another
// page or filter can be recognized and dropped instead of overwriting current
// state.

export const DEFAULT_PAGE_SIZE = 25
export const EXPORT_HISTORY_PAGE_SIZE = 20

export function pageRequestKey({ filter = '', taskId = '', search = '', lock = '', offset = 0 } = {}) {
  return JSON.stringify([filter, taskId, search, lock, offset])
}

export function pageParameters({ limit, offset = 0 } = {}) {
  const parameters = new URLSearchParams()
  if (limit !== null && limit !== undefined) parameters.set('limit', String(limit))
  if (offset) parameters.set('offset', String(offset))
  return parameters
}

// Request one extra record so a full page can say whether more history exists
// without a second round trip or a silent hard limit.
export function probePageSize(pageSize) {
  return pageSize + 1
}

export function splitProbedPage(items, pageSize) {
  const list = Array.isArray(items) ? items : []
  return {
    items: list.slice(0, pageSize),
    hasMore: list.length > pageSize,
  }
}

export function pageRangeLabel({ offset = 0, itemCount = 0, total = null } = {}) {
  if (!itemCount) return total === null ? '暂无记录' : `0 / ${total} 条`
  const start = offset + 1
  const end = offset + itemCount
  return total === null ? `${start}–${end} 条` : `${start}–${end} / ${total} 条`
}

export function nextPageOffset({ offset = 0, pageSize, hasMore = false } = {}) {
  return hasMore ? offset + pageSize : null
}

export function previousPageOffset({ offset = 0, pageSize } = {}) {
  return Math.max(0, offset - pageSize)
}

export function clampPageOffset(offset, total, pageSize) {
  const value = Number.isInteger(offset) && offset > 0 ? offset : 0
  if (!Number.isInteger(total) || total <= 0 || !Number.isInteger(pageSize) || pageSize <= 0) {
    return value
  }
  const lastOffset = Math.floor((total - 1) / pageSize) * pageSize
  return Math.min(value, lastOffset)
}

export function mergeTaskSampleCounts(tasks = [], byTask = {}) {
  const counts = byTask && typeof byTask === 'object' ? byTask : {}
  return (Array.isArray(tasks) ? tasks : []).map((task) => {
    const count = counts[task?.task_id]
    return {
      ...task,
      sampleCount: Number.isInteger(count) && count >= 0 ? count : 0,
    }
  })
}
