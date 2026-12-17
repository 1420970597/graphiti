export function normalizeSupportedExtensions(extensions) {
  if (!Array.isArray(extensions)) return []
  return [...new Set(extensions
    .filter((extension) => typeof extension === 'string')
    .map((extension) => extension.trim().toLowerCase())
    .filter((extension) => /^\.[a-z0-9]+$/.test(extension)))]
    .sort()
}

export function isSupportedDocumentFileName(fileName, extensions) {
  if (typeof fileName !== 'string') return false
  const baseName = fileName.split(/[\\/]/).pop() ?? ''
  const lastDot = baseName.lastIndexOf('.')
  if (lastDot <= 0) return false
  const extension = baseName.slice(lastDot).toLowerCase()
  return normalizeSupportedExtensions(extensions).includes(extension)
}
