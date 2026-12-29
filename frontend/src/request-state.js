// Latest-request coordination for async reads and shared row actions.
//
// A request gets a token bound to the session and key (a query or an export
// id) that started it. Only the token that is still active for the same
// session and key may settle. Older requests keep running, but their late
// result or failure cannot overwrite the state owned by a newer request.
//
// Long-running requests can also carry an AbortController. Superseding an
// active request aborts its controller so the underlying fetch stops instead
// of only being ignored, and invalidating a request aborts the active one
// before it can settle into newer state.

export function createRequestState() {
  return { sequence: 0, active: null }
}

export function beginRequest(state, { sessionEpoch, key = '', controller = null } = {}) {
  if (!state) return null
  // Abort the superseded request's controller before replacing the active
  // token, so a stale fetch cannot keep mutating state behind the newer one.
  const previous = state.active
  if (
    previous
    && previous.controller
    && previous.controller !== controller
    && !previous.controller.signal?.aborted
  ) {
    try { previous.controller.abort() } catch { /* best effort */ }
  }
  state.sequence += 1
  const token = { id: state.sequence, sessionEpoch, key, controller }
  state.active = token
  return token
}

// Convenience for callers that want a fresh controller bound to the new token.
export function beginAbortableRequest(state, { sessionEpoch, key = '' } = {}) {
  if (!state) return null
  const controller = new AbortController()
  const token = beginRequest(state, { sessionEpoch, key, controller })
  if (!token) return null
  return { token, controller, signal: controller.signal }
}

export function isCurrentRequest(state, token, { sessionEpoch, key = '' } = {}) {
  return Boolean(
    state
    && token
    && state.active === token
    && token.sessionEpoch === sessionEpoch
    && token.key === key,
  )
}

export function settleRequest(state, token, context) {
  if (!isCurrentRequest(state, token, context)) return false
  if (state.active === token) state.active = null
  return true
}

export function invalidateRequest(state) {
  if (!state) return
  const previous = state.active
  if (previous?.controller && !previous.controller.signal?.aborted) {
    try { previous.controller.abort() } catch { /* best effort */ }
  }
  state.sequence += 1
  state.active = null
}

// Abort the active request without invalidating its sequence. Used when a
// caller explicitly cancels and then wants to inspect or clear state itself.
export function abortActiveRequest(state) {
  if (!state) return false
  const active = state.active
  if (!active?.controller || active.controller.signal?.aborted) return false
  try { active.controller.abort() } catch { /* best effort */ }
  return true
}

export function getRequestSignal(state) {
  return state?.active?.controller?.signal ?? null
}
