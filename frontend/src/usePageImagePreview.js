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
  const [state, setState] = useState({ url: '', loading: false, error: '' })
  const regionKey = Array.isArray(region) ? region.join(',') : ''

  useEffect(() => {
    if (!documentId || !pageNumber) {
      setState({ url: '', loading: false, error: '' })
      return undefined
    }
    let active = true
    let objectUrl = ''
    setState((current) => ({ url: current.url, loading: true, error: '' }))
    loadPageImage(documentId, pageNumber, regionKey ? { region } : undefined)
      .then(({ blob }) => {
        objectUrl = URL.createObjectURL(blob)
        if (!active) {
          URL.revokeObjectURL(objectUrl)
          return
        }
        setState({ url: objectUrl, loading: false, error: '' })
      })
      .catch((error) => {
        if (active) setState({ url: '', loading: false, error: error.message })
      })
    return () => {
      active = false
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
    // regionKey covers the array's contents; the array itself is rebuilt on render.
  }, [documentId, pageNumber, regionKey, loadPageImage])

  return state
}
