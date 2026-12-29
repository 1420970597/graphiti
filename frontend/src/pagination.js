// Bounded list paging shared by the workspace tables.
//
// The UI asks the server for one page at a time. A request is identified by the
// session, filter, and offset that started it, so a late response for another
// page or filter can be recognized and dropped instead of overwriting current
// state.

export const DEFAULT_PAGE_SIZE = 25
export const EXPORT_HISTORY_PAGE_SIZE = 20
export const EXPORT_OPTION_LIMIT = 100
export const TEMPLATE_LIBRARY_LIMIT = 100
export const USERS_PAGE_SIZE = 25
export const OVERVIEW_DOCUMENT_WINDOW_SIZE = 25

const LIST_METADATA_KEY = 'listPageMetadata'

function parseHeaderInteger(headers, name, { minimum = 0, maximum = Number.MAX_SAFE_INTEGER } = {}) {
  if (!headers || typeof headers.get !== 'function') return null
  const value = headers.get(name)
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!/^\d+$/.test(trimmed)) return null
  const parsed = Number(trimmed)
  if (!Number.isSafeInteger(parsed) || parsed < minimum || parsed > maximum) return null
  return parsed
}

// Generic array-list pagination metadata carried in response headers. List
// response bodies stay arrays so existing clients keep their exact contract.
export function listMetadataFromHeaders(headers, { limit = null, offset = 0 } = {}) {
  const total = parseHeaderInteger(headers, 'X-Total-Count')
  const responseLimit = parseHeaderInteger(headers, 'X-Limit', { minimum: 1, maximum: 1000 })
  const responseOffset = parseHeaderInteger(headers, 'X-Offset')
    ?? (Number.isInteger(offset) && offset >= 0 ? offset : 0)
  const rawNextOffset = parseHeaderInteger(headers, 'X-Next-Offset')
  const nextOffset = rawNextOffset !== null && rawNextOffset > responseOffset
    ? rawNextOffset
    : null
  return {
    total,
    limit: responseLimit ?? (Number.isInteger(limit) && limit > 0 ? limit : null),
    offset: responseOffset,
    nextOffset,
    hasMore: nextOffset !== null,
  }
}

export function withListMetadata(items, metadata) {
  if (!Array.isArray(items)) return items
  Object.defineProperty(items, LIST_METADATA_KEY, {
    value: metadata,
    enumerable: false,
    configurable: true,
  })
  return items
}

export function readListMetadata(items) {
  if (!Array.isArray(items)) return null
  const metadata = items[LIST_METADATA_KEY]
  return metadata && typeof metadata === 'object' ? metadata : null
}

export function pageRequestKey({ filter = '', taskId = '', search = '', offset = 0 } = {}) {
  return JSON.stringify([filter, taskId, search, offset])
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
