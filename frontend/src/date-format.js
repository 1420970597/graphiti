const zhCnDateFormatter = new Intl.DateTimeFormat('zh-CN', {
  year: 'numeric',
  month: 'long',
  day: 'numeric',
})

const zhCnTimeFormatter = new Intl.DateTimeFormat('zh-CN', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

const zhCnDateTimeFormatter = new Intl.DateTimeFormat('zh-CN', {
  year: 'numeric',
  month: 'long',
  day: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

const DATE_ONLY_PATTERN = /^(\d{4})-(\d{2})-(\d{2})$/

function invalidTimestampFallback(value) {
  return typeof value === 'string' ? value : ''
}

function parseDisplayDate(value) {
  if (value == null) return null
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value
  }
  if (typeof value === 'string') {
    const raw = value.trim()
    if (!raw) return null
    const dateOnly = DATE_ONLY_PATTERN.exec(raw)
    if (dateOnly) {
      const year = Number(dateOnly[1])
      const month = Number(dateOnly[2])
      const day = Number(dateOnly[3])
      const localDate = new Date(year, month - 1, day)
      if (
        localDate.getFullYear() === year
        && localDate.getMonth() === month - 1
        && localDate.getDate() === day
      ) {
        return localDate
      }
      return null
    }
    const parsed = new Date(raw)
    return Number.isNaN(parsed.getTime()) ? null : parsed
  }
  if (typeof value === 'number') {
    const parsed = new Date(value)
    return Number.isNaN(parsed.getTime()) ? null : parsed
  }
  return null
}

function formatTimestamp(value, formatter) {
  if (value == null || (typeof value === 'string' && !value.trim())) return ''
  const date = parseDisplayDate(value)
  if (!date) return invalidTimestampFallback(value)
  return formatter.format(date)
}

export function formatDisplayDate(value) {
  return formatTimestamp(value, zhCnDateFormatter)
}

export function formatDisplayTime(value) {
  const date = parseDisplayDate(value)
  if (!date) return ''
  return zhCnTimeFormatter.format(date)
}

export function formatDisplayDateTime(value) {
  return formatTimestamp(value, zhCnDateTimeFormatter)
}
