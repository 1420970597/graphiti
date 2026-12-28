import React, { useEffect, useRef } from 'react'
import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { Button } from '@openuidev/react-ui/Button'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Ban, Copy, Ellipsis, GitCompare } from 'lucide-react'
import './ScenarioRowActions.css'

const SCENARIO_CLONE_STATUSES = ['approved', 'published', 'inactive', 'rejected']

const SCENARIO_ACTION_ICONS = {
  clone: Copy,
  deactivate: Ban,
  diff: GitCompare,
}

export function scenarioActionKey(scenario = {}, action = '') {
  return `${scenario?.template_id ?? ''}:${scenario?.version ?? ''}:${action}`
}

export function scenarioPrimaryAction(
  scenario = {},
  {
    canManageScenarios = false,
    canReviewScenarios = false,
    canInstantiateScenarios = false,
  } = {},
) {
  const status = scenario?.status
  if (canManageScenarios && status === 'draft') {
    return { key: 'submit', label: '提交审核', loadingLabel: '提交中…' }
  }
  if (canReviewScenarios && status === 'in_review') {
    return { key: 'review', label: '审核', loadingLabel: '' }
  }
  if (canManageScenarios && status === 'approved') {
    return { key: 'publish', label: '发布版本', loadingLabel: '发布中…' }
  }
  // Instantiation uses the API's exact roles and only applies to a published
  // immutable version, independent of template management capability.
  if (canInstantiateScenarios && status === 'published') {
    return { key: 'instantiate', label: '实例化', loadingLabel: '' }
  }
  return null
}

export function scenarioSecondaryActions(
  scenario = {},
  {
    canManageScenarios = false,
    scenarioAction = '',
    scenarioDiffLoading = false,
  } = {},
) {
  const status = scenario?.status
  const version = Number(scenario?.version)
  const actions = []

  if (canManageScenarios && SCENARIO_CLONE_STATUSES.includes(status)) {
    actions.push({
      key: 'clone',
      label: '复制为新版本',
      destructive: false,
      disabled: Boolean(scenarioAction),
    })
  }
  if (Number.isFinite(version) && version > 1) {
    actions.push({
      key: 'diff',
      label: '查看差异',
      destructive: false,
      disabled: Boolean(scenarioDiffLoading),
    })
  }
  if (canManageScenarios && status === 'published') {
    const deactivateKey = scenarioActionKey(scenario, 'deactivate')
    actions.push({
      key: 'deactivate',
      label: scenarioAction === deactivateKey ? '停用中…' : '停用版本',
      destructive: true,
      disabled: Boolean(scenarioAction),
    })
  }

  return actions
}

export function scenarioDeactivateConfirmation(scenario = {}) {
  const name = String(scenario?.name ?? '').trim() || '未命名场景'
  const version = scenario?.version
  const templateId = String(scenario?.template_id ?? '').trim()
  return {
    title: `停用场景版本「${name}」v${version}`,
    target: `${name} · v${version}`,
    templateLabel: templateId ? `模板 ID：${templateId}` : '',
    impact: '已有快照和任务不会被修改，但新任务将不能再使用该版本。',
  }
}

function ScenarioActionIcon({ actionKey }) {
  const Icon = SCENARIO_ACTION_ICONS[actionKey]
  return Icon ? <Icon size={14} aria-hidden="true" /> : null
}

export function ScenarioRowActions({
  scenario,
  canManageScenarios = false,
  canReviewScenarios = false,
  canInstantiateScenarios = false,
  scenarioAction = '',
  scenarioReviewSaving = false,
  scenarioDiffLoading = false,
  onReview,
  onSubmitForReview,
  onPublish,
  onClone,
  onDeactivate,
  onViewDiff,
  onInstantiate,
}) {
  const triggerRef = useRef(null)
  const pendingActionRef = useRef(null)
  useEffect(() => () => {
    if (pendingActionRef.current === null) return
    window.clearTimeout(pendingActionRef.current)
    pendingActionRef.current = null
  }, [])
  const primary = scenarioPrimaryAction(scenario, {
    canManageScenarios,
    canReviewScenarios,
    canInstantiateScenarios,
  })
  const secondaryActions = scenarioSecondaryActions(scenario, {
    canManageScenarios,
    scenarioAction,
    scenarioDiffLoading,
  })
  if (!primary && secondaryActions.length === 0) return null

  const primaryDisabled = primary?.key === 'review'
    ? Boolean(scenarioAction) || scenarioReviewSaving
    : Boolean(scenarioAction)
  const primaryLabel = primary && primary.loadingLabel
    && scenarioAction === scenarioActionKey(scenario, primary.key)
    ? primary.loadingLabel
    : primary?.label
  const menuDisabled = secondaryActions.every((action) => action.disabled)

  function handlePrimary() {
    if (primary?.key === 'submit') {
      onSubmitForReview?.(scenario.template_id, scenario.version)
    } else if (primary?.key === 'review') {
      onReview?.(scenario)
    } else if (primary?.key === 'publish') {
      onPublish?.(scenario.template_id, scenario.version)
    } else if (primary?.key === 'instantiate') {
      onInstantiate?.(scenario)
    }
  }

  function handleSecondary(actionKey) {
    // Wait for the menu to close and restore trigger focus before a follow-up modal opens.
    const triggerElement = triggerRef.current
    if (pendingActionRef.current !== null) window.clearTimeout(pendingActionRef.current)
    pendingActionRef.current = window.setTimeout(() => {
      pendingActionRef.current = null
      if (actionKey === 'clone') {
        onClone?.(scenario)
      } else if (actionKey === 'deactivate') {
        onDeactivate?.(scenario, triggerElement)
      } else if (actionKey === 'diff') {
        onViewDiff?.(scenario.template_id, scenario.name, scenario.version - 1, scenario.version)
      }
    }, 0)
  }

  const menuLabel = `更多操作：${scenario.name} v${scenario.version}`

  return <div className="scenario-row-actions">
    {primary && <Button
      variant="primary"
      size="small"
      type="button"
      disabled={primaryDisabled}
      onClick={handlePrimary}
    >{primaryLabel}</Button>}
    {secondaryActions.length > 0 && <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <IconButton
          ref={triggerRef}
          type="button"
          className="scenario-row-menu-trigger"
          variant="secondary"
          size="small"
          shape="square"
          icon={<Ellipsis size={16} aria-hidden="true" />}
          aria-label={menuLabel}
          title={menuLabel}
          disabled={menuDisabled}
        />
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          className="scenario-row-menu-content"
          side="bottom"
          align="end"
          sideOffset={4}
          collisionPadding={8}
        >
          {secondaryActions.map((action, index) => <React.Fragment key={action.key}>
            {action.destructive && index > 0 && <DropdownMenu.Separator className="scenario-row-menu-separator" />}
            <DropdownMenu.Item
              asChild
              disabled={action.disabled}
              onSelect={() => handleSecondary(action.key)}
            >
              <Button
                type="button"
                variant="tertiary"
                size="small"
                buttonType={action.destructive ? 'destructive' : 'normal'}
                className={`scenario-row-menu-item${action.destructive ? ' scenario-row-menu-item--danger' : ''}`}
                iconLeft={<ScenarioActionIcon actionKey={action.key} />}
                disabled={action.disabled}
              >{action.label}</Button>
            </DropdownMenu.Item>
          </React.Fragment>)}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>}
  </div>
}
