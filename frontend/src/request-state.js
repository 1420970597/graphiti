// Latest-request coordination for async reads and shared row actions.
//
// A request gets a token bound to the session and key (a query or an export
// id) that started it. Only the token that is still active for the same
// session and key may settle. Older requests keep running, but their late
// result or failure cannot overwrite the state owned by a newer request.

export function createRequestState() {
  return { sequence: 0, active: null }
}

export function beginRequest(state, { sessionEpoch, key = '' } = {}) {
  if (!state) return null
  state.sequence += 1
  state.active = { id: state.sequence, sessionEpoch, key }
  return state.active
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
  state.active = null
  return true
}

export function invalidateRequest(state) {
  if (!state) return
  state.sequence += 1
  state.active = null
}
