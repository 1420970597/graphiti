// One in-flight operation per dialog.
//
// A dialog can be closed and reopened (or the session can be replaced by
// logout/login) while an older request is still running. Settlements, error
// feedback and "saving" flags from such a request must not touch the dialog
// that is open now. Each operation gets a token bound to its sequence number
// and to the session epoch that started it; only the active token may settle.

export function createDialogOperationState() {
  return { sequence: 0, active: null }
}

// Returns the operation token, or null when the same dialog already has an
// operation in flight. This check is synchronous, so a second submit that
// happens before React re-renders cannot start a duplicate request.
export function beginDialogOperation(state, sessionEpoch) {
  if (!state) return null
  if (state.active && state.active.sessionEpoch === sessionEpoch) return null
  state.sequence += 1
  state.active = { id: state.sequence, sessionEpoch }
  return state.active
}

export function isCurrentDialogOperation(state, token, sessionEpoch) {
  return Boolean(
    state
    && token
    && state.active === token
    && token.sessionEpoch === sessionEpoch,
  )
}

// Clears the operation only when it still belongs to the active token. A
// stale request must not reset the saving flag of a newer operation.
export function settleDialogOperation(state, token, sessionEpoch) {
  if (!isCurrentDialogOperation(state, token, sessionEpoch)) return false
  state.active = null
  return true
}

// Called when the dialog is reopened or the workspace is reset: any pending
// operation becomes stale and its late success/failure is ignored.
export function invalidateDialogOperation(state) {
  if (!state) return
  state.sequence += 1
  state.active = null
}
