import { useEffect, useState } from 'react'

// Load one PDF page preview and keep only the response for the latest
// document/page/region request. Changing any of them invalidates the previous
// request, so a late response cannot overwrite the current preview.
export function usePageImagePreview({
  documentId,
  pageNumber,
  region = null,
  loadPageImage,
}) {
  const [settled, setSettled] = useState(null)
  const regionKey = Array.isArray(region) ? region.join(',') : ''
  const requestKey = documentId && pageNumber ? JSON.stringify([documentId, pageNumber, regionKey]) : ''

  useEffect(() => {
    setSettled(null)
    if (!requestKey) return undefined
    let active = true
    let objectUrl = ''
    loadPageImage(documentId, pageNumber, regionKey ? { region } : undefined)
      .then(({ blob }) => {
        objectUrl = URL.createObjectURL(blob)
        if (!active) {
          URL.revokeObjectURL(objectUrl)
          return
        }
        setSettled({ requestKey, loadPageImage, url: objectUrl, error: '' })
      })
      .catch((error) => {
        if (active) setSettled({ requestKey, loadPageImage, url: '', error: error.message })
      })
    return () => {
      active = false
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
    // regionKey covers the array's contents; the array itself is rebuilt on render.
  }, [requestKey, documentId, pageNumber, regionKey, loadPageImage])

  if (settled?.requestKey === requestKey && settled.loadPageImage === loadPageImage) {
    return { url: settled.url, loading: false, error: settled.error }
  }
  return { url: '', loading: Boolean(requestKey), error: '' }
}
