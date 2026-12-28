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

export function WorkspaceToast({ toast, onDismiss }) {
  const assertive = isAssertiveWorkspaceToast(toast)
  return (
    <div className="workspace-toast">
      <div className="workspace-toast-message">
        <div role="status" aria-live="polite" aria-atomic="true">
          {toast && !assertive ? <ToastCallout key={toast.id} toast={toast} /> : null}
        </div>
        <div role="alert" aria-live="assertive" aria-atomic="true">
          {toast && assertive ? <ToastCallout key={toast.id} toast={toast} /> : null}
        </div>
      </div>
      {toast && (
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
      )}
    </div>
  )
}
