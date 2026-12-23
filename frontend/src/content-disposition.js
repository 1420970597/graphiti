// Extracts a browser-safe download name from a Content-Disposition header.
//
// RFC 6266 responses may carry a plain `filename` and an RFC 5987 extended
// `filename*=UTF-8''...` value. The extended value wins only when it decodes
// as UTF-8; otherwise the plain value, then the caller's default is used.
// Quoted values are split without treating semicolons inside quotes as
// parameter separators.

function splitParameters(header) {
  const parts = []
  let current = ''
  let quoted = false
  let escaped = false
  for (const char of header) {
    if (escaped) {
      current += char
      escaped = false
    } else if (quoted && char === '\\') {
      current += char
      escaped = true
    } else if (char === '"') {
      quoted = !quoted
      current += char
    } else if (char === ';' && !quoted) {
      parts.push(current)
      current = ''
    } else {
      current += char
    }
  }
  parts.push(current)
  return parts
}

function unquote(value) {
  if (!value.startsWith('"')) return value
  let result = ''
  for (let index = 1; index < value.length; index += 1) {
    const char = value[index]
    const next = value[index + 1]
    // Only the two quoted-pair escapes that matter for filenames are consumed;
    // other backslashes stay so path cleanup can still see Windows separators.
    if (char === '\\' && (next === '"' || next === '\\')) {
      result += next
      index += 1
    } else if (char === '"') {
      break
    } else {
      result += char
    }
  }
  return result
}

function readParameter(part) {
  const equals = part.indexOf('=')
  if (equals <= 0) return null
  return [part.slice(0, equals).trim().toLowerCase(), unquote(part.slice(equals + 1).trim())]
}

function decodeExtendedValue(value) {
  const charsetEnd = value.indexOf("'")
  const languageEnd = charsetEnd < 0 ? -1 : value.indexOf("'", charsetEnd + 1)
  if (charsetEnd <= 0 || languageEnd < 0) return ''
  if (value.slice(0, charsetEnd).trim().toLowerCase() !== 'utf-8') return ''
  try {
    return decodeURIComponent(value.slice(languageEnd + 1))
  } catch {
    return ''
  }
}

// A server-supplied name must not choose a directory or inject control
// characters. Keep the last POSIX or Windows path component only.
function sanitize(value) {
  if (typeof value !== 'string') return ''
  const baseName = value.split(/[\\/]/).pop() ?? ''
  return baseName.replace(/[\u0000-\u001f\u007f-\u009f]/g, '').trim()
}

export function parseContentDispositionFileName(disposition, fallback = '') {
  const parameters = new Map()
  if (typeof disposition === 'string') {
    for (const part of splitParameters(disposition)) {
      const parameter = readParameter(part)
      // RFC 6266: the first instance of a parameter wins.
      if (parameter && !parameters.has(parameter[0])) parameters.set(parameter[0], parameter[1])
    }
  }
  const extendedName = sanitize(decodeExtendedValue(parameters.get('filename*') ?? ''))
  if (extendedName) return extendedName
  return sanitize(parameters.get('filename') ?? '') || fallback
}
