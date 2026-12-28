import React, { useId } from 'react'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { Label } from '@openuidev/react-ui/Label'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import {
  createEmptyScenarioInstanceDraft,
  diffScenarioInstance,
  formatScenarioInstanceChange,
  parseScenarioInstanceDraft,
  SCENARIO_INSTANCE_OVERRIDE_FIELDS,
  scenarioTemplateKey,
} from './scenario-instance-state.js'

export function ScenarioInstanceChangeList({
  changes = [],
  emptyText = '当前实例参数与覆盖未改变模板字段。',
}) {
  if (!changes.length) return <p className="secondary-text">{emptyText}</p>
  return <div className="coverage-uncovered">
    <ul>
      {changes.map((change) => <li key={change.path}>
        <code>{change.path}</code>
        <span>{formatScenarioInstanceChange(change)}</span>
      </li>)}
    </ul>
  </div>
}

export function ScenarioInstanceFields({ template = null, draft, onFieldChange, disabled = false }) {
  const parametersId = useId()
  const overridesId = useId()
  const activeDraft = draft ?? createEmptyScenarioInstanceDraft()
  const parsed = parseScenarioInstanceDraft(activeDraft)
  const changes = template && parsed.valid
    ? diffScenarioInstance(template, {
      inputParameters: parsed.inputParameters,
      overrides: parsed.overrides,
    })
    : []
  const summaryState = parsed.valid
    ? changes.length ? ` · ${changes.length} 项覆盖` : ' · 未覆盖'
    : ' · JSON 待修正'

  return <details
    className="advanced-fields scenario-advanced-parameters"
    data-template-key={scenarioTemplateKey(template)}
  >
    <summary>实例参数与允许覆盖（可选）{summaryState}</summary>
    <div className="form-grid">
      <p className="secondary-text">为当前已发布模板创建不可变场景快照。实例参数会合并到模板 parameters，覆盖仅适用于允许字段；更改模板会清空此草稿。</p>
      <FormControl className="field-control">
        <Label htmlFor={parametersId}>实例参数 JSON 对象</Label>
        <TextArea
          id={parametersId}
          value={activeDraft.parametersJson}
          onChange={(event) => onFieldChange?.('parametersJson', event.target.value)}
          rows={4}
          spellCheck="false"
          disabled={disabled}
          aria-invalid={Boolean(parsed.parametersError)}
          placeholder={'{"sea_state": 3}'}
        />
      </FormControl>
      {parsed.parametersError && <Callout variant="danger" title="实例参数格式无效" description={parsed.parametersError} />}
      <FormControl className="field-control">
        <Label htmlFor={overridesId}>允许覆盖字段 JSON 对象</Label>
        <TextArea
          id={overridesId}
          value={activeDraft.overridesJson}
          onChange={(event) => onFieldChange?.('overridesJson', event.target.value)}
          rows={4}
          spellCheck="false"
          disabled={disabled}
          aria-invalid={Boolean(parsed.overridesError)}
          placeholder={'{"description":"实例说明","objectives":["目标"]}'}
        />
      </FormControl>
      {parsed.overridesError && <Callout variant="danger" title="允许覆盖格式无效" description={parsed.overridesError} />}
      <p className="secondary-text">允许覆盖字段：{SCENARIO_INSTANCE_OVERRIDE_FIELDS.join('、')}。此处仅预览差异，不会修改模板或历史快照。</p>
      {template && parsed.valid && <div className="scenario-editor-group">
        <div className="page-content-block-heading">
          <h4>实例差异预览</h4>
          <Tag
            size="sm"
            variant={changes.length ? 'info' : 'neutral'}
            text={changes.length ? `${changes.length} 项字段变化` : '无字段变化'}
          />
        </div>
        <ScenarioInstanceChangeList changes={changes} />
      </div>}
      {!template && <p className="secondary-text">选择已发布场景版本后可预览实例差异。</p>}
    </div>
  </details>
}
