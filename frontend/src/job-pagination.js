// Job list/event pagination metadata is carried in response headers so the
// API keeps returning the existing JSON arrays for older clients.

export const JOB_HISTORY_PAGE_SIZE = 25
export const JOB_EVENTS_PAGE_SIZE = 10

const LIST_METADATA_KEY = 'jobListPageMetadata'
const EVENTS_METADATA_KEY = 'jobEventsPageMetadata'

function headerValue(headers, name) {
  if (!headers || typeof headers.get !== 'function') return null
  const value = headers.get(name)
  return typeof value === 'string' ? value : null
}

function parseHeaderInteger(headers, name, { minimum = 0, maximum = Number.MAX_SAFE_INTEGER } = {}) {
  const raw = headerValue(headers, name)
  if (raw === null) return null
  const trimmed = raw.trim()
  if (!/^\d+$/.test(trimmed)) return null
  const value = Number(trimmed)
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum) return null
  return value
}

export function jobListMetadataFromHeaders(headers, { limit = 100, offset = 0 } = {}) {
  const total = parseHeaderInteger(headers, 'X-Total-Count')
  const responseLimit = parseHeaderInteger(headers, 'X-Limit', { minimum: 1, maximum: 1000 })
  const responseOffset = parseHeaderInteger(headers, 'X-Offset') ?? (Number.isInteger(offset) && offset >= 0 ? offset : 0)
  const rawNextOffset = parseHeaderInteger(headers, 'X-Next-Offset')
  const nextOffset = rawNextOffset !== null && rawNextOffset > responseOffset ? rawNextOffset : null
  return {
    total,
    limit: responseLimit ?? (Number.isInteger(limit) && limit > 0 ? limit : null),
    offset: responseOffset,
    nextOffset,
    hasMore: nextOffset !== null,
  }
}

export function jobEventsMetadataFromHeaders(headers, { limit = JOB_EVENTS_PAGE_SIZE } = {}) {
  const total = parseHeaderInteger(headers, 'X-Total-Count')
  const responseLimit = parseHeaderInteger(headers, 'X-Limit', { minimum: 1, maximum: 1000 })
  const nextBeforeEventId = parseHeaderInteger(headers, 'X-Next-Before-Event-Id', { minimum: 1 })
  const hasMoreHeader = headerValue(headers, 'X-Has-More')
  const hasMore = hasMoreHeader === 'true'
    || (hasMoreHeader === null && nextBeforeEventId !== null)
  return {
    total,
    limit: responseLimit ?? (Number.isInteger(limit) && limit > 0 ? limit : null),
    hasMore,
    nextBeforeEventId: hasMore ? nextBeforeEventId : null,
  }
}

export function withJobListMetadata(items, metadata) {
  if (!Array.isArray(items)) return items
  Object.defineProperty(items, LIST_METADATA_KEY, {
    value: metadata,
    enumerable: false,
    configurable: true,
  })
  return items
}

export function readJobListMetadata(items) {
  if (!Array.isArray(items)) return null
  const metadata = items[LIST_METADATA_KEY]
  return metadata && typeof metadata === 'object' ? metadata : null
}

export function withJobEventsMetadata(events, metadata) {
  if (!Array.isArray(events)) return events
  Object.defineProperty(events, EVENTS_METADATA_KEY, {
    value: metadata,
    enumerable: false,
    configurable: true,
  })
  return events
}

export function readJobEventsMetadata(events) {
  if (!Array.isArray(events)) return null
  const metadata = events[EVENTS_METADATA_KEY]
  return metadata && typeof metadata === 'object' ? metadata : null
}

export function mergeJobEvents(current, incoming) {
  const byId = new Map()
  for (const events of [current, incoming]) {
    if (!Array.isArray(events)) continue
    for (const event of events) {
      if (!event || typeof event !== 'object' || !Number.isInteger(event.event_id)) continue
      byId.set(event.event_id, event)
    }
  }
  return [...byId.values()].sort((left, right) => right.event_id - left.event_id)
}
