// Stable request identity for idempotent mutations.
//
// The server accepts an Idempotency-Key header for several expensive writes.
// Generating a fresh random key on every click makes that protection useless:
// a retry or a second submit after a lost response becomes a new paid request.
// Derive the key from the canonical request content instead, so the same form
// payload reuses the same key while a changed payload gets a new one.

function canonicalValue(value) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') {
    return JSON.stringify(value)
  }
  if (typeof value === 'number') {
    return Number.isFinite(value) ? JSON.stringify(value) : JSON.stringify(String(value))
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalValue(item === undefined ? null : item)).join(',')}]`
  }
  if (value && typeof value === 'object') {
    const entries = Object.keys(value)
      .filter((key) => value[key] !== undefined)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonicalValue(value[key])}`)
    return `{${entries.join(',')}}`
  }
  return JSON.stringify(String(value))
}

export function canonicalRequestValue(value) {
  return canonicalValue(value)
}

function hash32(text, seed, prime) {
  let hash = seed >>> 0
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index)
    hash = Math.imul(hash, prime) >>> 0
  }
  return hash >>> 0
}

function hex32(value) {
  return value.toString(16).padStart(8, '0')
}

export function stableIdempotencyKey(prefix, payload) {
  const label = String(prefix ?? 'request')
    .replace(/[^A-Za-z0-9._:-]/g, '_')
    .slice(0, 150) || 'request'
  const canonical = canonicalValue(payload)
  const first = hash32(canonical, 0x811c9dc5, 0x01000193)
  const second = hash32(canonical, 0x9e3779b9, 0x85ebca6b)
  // Server idempotency keys are capped at 200 characters; 150 + ':' + 16 hex
  // stays comfortably inside that bound.
  return `${label}:${hex32(first)}${hex32(second)}`
}
