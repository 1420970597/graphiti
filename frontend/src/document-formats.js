export function normalizeSupportedExtensions(extensions) {
  if (!Array.isArray(extensions)) return []
  return [...new Set(extensions
    .filter((extension) => typeof extension === 'string')
    .map((extension) => extension.trim().toLowerCase())
    .filter((extension) => /^\.[a-z0-9]+$/.test(extension)))]
    .sort()
}

// Matches the server's per-file MAX_DOCUMENT_BYTES. Proxies can limit the whole
// multipart body, including its metadata and framing.
// The server exposes the authoritative value on /documents/formats; this is the
// fallback for older servers that only return extensions.
export const DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES = 512 * 1024 * 1024

export function normalizeDocumentMaxBytes(value) {
  return Number.isInteger(value) && value > 0 ? value : DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES
}

const DOCUMENT_SIZE_UNITS = [
  ['GiB', 1024 ** 3],
  ['MiB', 1024 ** 2],
  ['KiB', 1024],
  ['B', 1],
]

export function formatDocumentFileSize(bytes) {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) return ''
  const [unit, size] = DOCUMENT_SIZE_UNITS.find(([, unitSize]) => bytes >= unitSize) ?? ['B', 1]
  const rounded = Math.round((bytes / size) * 10) / 10
  return `${Number.isInteger(rounded) ? rounded : rounded.toFixed(1)} ${unit}`
}

export function isSupportedDocumentFileName(fileName, extensions) {
  if (typeof fileName !== 'string') return false
  const baseName = fileName.split(/[\\/]/).pop() ?? ''
  const lastDot = baseName.lastIndexOf('.')
  if (lastDot <= 0) return false
  const extension = baseName.slice(lastDot).toLowerCase()
  return normalizeSupportedExtensions(extensions).includes(extension)
}
