import React, { useId, useState } from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { Input } from '@openuidev/react-ui/Input'
import { Label } from '@openuidev/react-ui/Label'

// Region coordinates are fractions of the displayed page (rotation included),
// with the origin at the top-left corner, matching the page image API.
export const PAGE_REGION_FIELDS = [
  { key: 'left', label: '左边界' },
  { key: 'top', label: '上边界' },
  { key: 'right', label: '右边界' },
  { key: 'bottom', label: '下边界' },
]

export const EMPTY_PAGE_REGION_INPUT = { left: '', top: '', right: '', bottom: '' }

const DECIMAL_INPUT = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/

export function parsePageRegionInputs(values = {}) {
  const numbers = {}
  for (const { key, label } of PAGE_REGION_FIELDS) {
    const raw = String(values?.[key] ?? '').trim()
    if (!raw) return { error: `请填写${label}。` }
    if (!DECIMAL_INPUT.test(raw)) return { error: `${label}必须是有限数字。` }
    const number = Number(raw)
    if (!Number.isFinite(number)) return { error: `${label}必须是有限数字。` }
    if (number < 0 || number > 1) return { error: `${label}必须在 0–1 之间。` }
    numbers[key] = number
  }
  if (!(numbers.left < numbers.right) || !(numbers.top < numbers.bottom)) {
    return { error: '区域必须满足左边界 < 右边界且上边界 < 下边界。' }
  }
  return { region: [numbers.left, numbers.top, numbers.right, numbers.bottom] }
}

function formatAppliedRegion(region) {
  return region.map((value) => String(Number(value.toFixed(4)))).join(', ')
}

export function PageRegionControls({
  disabled = false,
  appliedRegion = null,
  onApply,
  onReset,
}) {
  const fieldId = useId()
  const [values, setValues] = useState(EMPTY_PAGE_REGION_INPUT)
  const [error, setError] = useState('')

  function updateValue(key, value) {
    setValues((current) => ({ ...current, [key]: value }))
    setError('')
  }

  function applyRegion(event) {
    event.preventDefault()
    const parsed = parsePageRegionInputs(values)
    if (parsed.error) {
      setError(parsed.error)
      return
    }
    setError('')
    onApply?.(parsed.region)
  }

  function resetRegion() {
    setValues(EMPTY_PAGE_REGION_INPUT)
    setError('')
    onReset?.()
  }

  return <form className="page-region-controls" aria-label="PDF 页面区域裁剪" onSubmit={applyRegion}>
    <div className="page-region-heading">
      <strong>区域裁剪</strong>
      <span>{appliedRegion ? `当前区域 ${formatAppliedRegion(appliedRegion)}` : '当前显示整页'}</span>
    </div>
    <div className="page-region-fields">
      {PAGE_REGION_FIELDS.map(({ key, label }) => {
        const inputId = `${fieldId}-${key}`
        return <FormControl className="page-region-field" key={key}>
          <Label htmlFor={inputId}>{label}</Label>
          <Input
            id={inputId}
            inputMode="decimal"
            autoComplete="off"
            placeholder="0–1"
            value={values[key]}
            disabled={disabled}
            onChange={(event) => updateValue(key, event.target.value)}
          />
        </FormControl>
      })}
    </div>
    <div className="page-region-actions">
      <Button type="submit" variant="secondary" size="small" disabled={disabled}>应用区域</Button>
      <Button type="button" variant="tertiary" size="small" disabled={disabled && !appliedRegion} onClick={resetRegion}>重置为整页</Button>
    </div>
    <p className="page-region-hint">{'四项需同时填写；坐标为显示页面的归一化比例（0–1，左上角原点），且左边界 < 右边界、上边界 < 下边界。'}</p>
    {error && <p className="field-error" role="alert">{error}</p>}
  </form>
}
