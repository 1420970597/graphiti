import React from 'react'
import { Callout } from '@openuidev/react-ui/Callout'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { X } from 'lucide-react'
import { isAssertiveWorkspaceToast, workspaceToastTitle } from './workspace-toast.js'

function ToastCallout({ toast }) {
  return (
    <Callout
      variant={toast.variant}
      title={workspaceToastTitle(toast.variant)}
      description={toast.text}
    />
  )
}

function ToastRow({ toast, onDismiss }) {
  const assertive = isAssertiveWorkspaceToast(toast)
  return (
    <div className="workspace-toast">
      <div className="workspace-toast-message">
        <div
          role={assertive ? 'alert' : 'status'}
          aria-live={assertive ? 'assertive' : 'polite'}
          aria-atomic="true"
        >
          <ToastCallout key={toast.id} toast={toast} />
        </div>
      </div>
      <IconButton
        type="button"
        className="workspace-toast-dismiss"
        icon={<X size={14} />}
        aria-label="关闭通知"
        title="关闭通知"
        variant="tertiary"
        size="2-extra-small"
        onClick={() => onDismiss(toast.id)}
      />
    </div>
  )
}

export function WorkspaceToast({ toast = null, toasts, onDismiss }) {
  const items = (Array.isArray(toasts) ? toasts : toast ? [toast] : []).filter(Boolean)
  if (items.length === 0) return null
  return (
    <div className="workspace-toast-list">
      {items.map((item) => <ToastRow key={item.id} toast={item} onDismiss={onDismiss} />)}
    </div>
  )
}
