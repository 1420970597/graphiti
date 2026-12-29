// Integrity diagnostics can contain page-number lists proportional to the
// document. Render a bounded prefix with an explicit remaining count instead
// of joining an unbounded list into one cell.
export const DETAIL_INTEGRITY_PAGE_LIMIT = 50

export function formatDetailPageNumbers(values, limit = DETAIL_INTEGRITY_PAGE_LIMIT) {
  if (!Array.isArray(values) || !values.length) return '无'
  const normalizedLimit = Number.isInteger(limit) && limit > 0
    ? limit
    : DETAIL_INTEGRITY_PAGE_LIMIT
  if (values.length <= normalizedLimit) return values.join('、')
  return `${values.slice(0, normalizedLimit).join('、')}… 等共 ${values.length} 页`
}
