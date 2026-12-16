export function preserveChunkProfileWrite(state) {
  return state.operation === 'apply'
    ? state
    : { loading: false, operation: '', error: '' }
}

export function isCurrentChunkProfileRequest({
  requestId,
  latestRequestId,
  sourceSnapshot,
  latestSourceSnapshot,
}) {
  return requestId === latestRequestId && sourceSnapshot === latestSourceSnapshot
}
