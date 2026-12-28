// Session generation tracking for authenticated business requests.
//
// A 401 may only end the session that issued the request. Comparing token
// values alone is not enough: the same token value can reappear after a logout
// and a new login, so every request also captures the generation it started
// under. Each session transition (login, logout, expiry) advances the
// generation, and a late response from an older generation is ignored.
export function createSessionExpiryGuard() {
  let generation = 0
  return {
    capture(token) {
      return {
        token: typeof token === 'string' ? token : '',
        generation,
      }
    },
    invalidate() {
      generation += 1
    },
    claim(captured, currentToken) {
      if (!captured || !captured.token) return false
      if (captured.generation !== generation) return false
      if (captured.token !== currentToken) return false
      generation += 1
      return true
    },
  }
}

// The login form owns credential errors, logout owns revocation errors, and
// startup verification owns /me recovery, so their 401 responses must not
// trigger the global session-expiry transition.
const SESSION_EXPIRY_EXEMPT_PATHS = new Set(['/auth/login', '/auth/logout', '/me'])

export function isSessionExpiryExemptPath(path) {
  const pathname = String(path ?? '').split('?')[0]
  return SESSION_EXPIRY_EXEMPT_PATHS.has(pathname)
}
