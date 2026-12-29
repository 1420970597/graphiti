import {
  beginDialogOperation,
  isCurrentDialogOperation,
  settleDialogOperation,
} from './dialog-operation-state.js'
import { PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH, textLimitError } from './input-limits.js'
import {
  beginRequest,
  invalidateRequest,
  isCurrentRequest,
} from './request-state.js'
import { formatUserFacingError } from './user-facing-errors.js'

// Account session reads and self-service writes are stateful across awaits:
// a late response from an old account or dialog must not settle into the
// current session. Keep that coordination in one callable unit so tests can
// exercise the exact production flow without slicing it out of main.jsx.
export function createAccountSessionActions({
  sessionEpoch,
  sessionsRequest,
  pageRef,
  tokenPresent,
  shouldLoadAccountSessions,
  normalizeSessionList,
  accountApi,
  setSessions,
  setSessionsState,
  setSessionAction,
  sessionActionOperation,
  passwordOperation,
  setPasswordState,
  logout,
  notify,
  FormDataImpl = null,
}) {
  function reloadSessions() {
    if (!shouldLoadAccountSessions({ page: pageRef.current, tokenPresent })) {
      invalidateRequest(sessionsRequest.current)
      setSessions([])
      setSessionsState({ loading: false, error: '' })
      return
    }
    const request = beginRequest(sessionsRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key: pageRef.current,
    })
    // Compare against the live page as well: a read that started on the
    // account page may not settle after navigation (or in another session).
    const isCurrentRead = () => isCurrentRequest(sessionsRequest.current, request, {
      sessionEpoch: sessionEpoch.current,
      key: pageRef.current,
    })
    setSessionsState({ loading: true, error: '' })
    accountApi.listSessions().then((result) => {
      if (!isCurrentRead()) return
      setSessions(normalizeSessionList(result))
      setSessionsState({ loading: false, error: '' })
    }).catch((error) => {
      if (!isCurrentRead()) return
      setSessionsState({ loading: false, error: formatUserFacingError(error) })
    })
  }

  async function revokeOwnSession(session) {
    const sessionId = session?.session_id
    if (!sessionId) return
    // Ownership is claimed synchronously, so a second click before React
    // re-renders cannot start a duplicate request for the same session.
    const operation = beginDialogOperation(sessionActionOperation.current, sessionEpoch.current)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      sessionActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    setSessionAction(sessionId)
    try {
      await accountApi.revokeSession(sessionId)
      if (!isCurrentOperation()) return
      if (session.current) {
        logout()
        return
      }
      reloadSessions()
    } catch (error) {
      if (isCurrentOperation()) notify('danger', formatUserFacingError(error, { prefix: '撤销会话失败' }))
    } finally {
      if (settleDialogOperation(sessionActionOperation.current, operation, sessionEpoch.current)) {
        setSessionAction('')
      }
    }
  }

  async function revokeOtherSessions() {
    const operation = beginDialogOperation(sessionActionOperation.current, sessionEpoch.current)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      sessionActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    setSessionAction('others')
    try {
      await accountApi.revokeOtherSessions()
      if (!isCurrentOperation()) return
      reloadSessions()
    } catch (error) {
      if (isCurrentOperation()) notify('danger', formatUserFacingError(error, { prefix: '撤销其他会话失败' }))
    } finally {
      if (settleDialogOperation(sessionActionOperation.current, operation, sessionEpoch.current)) {
        setSessionAction('')
      }
    }
  }

  async function changeOwnPassword(event) {
    event.preventDefault()
    const form = event.currentTarget
    const FormDataConstructor = FormDataImpl ?? globalThis.FormData
    const formData = new FormDataConstructor(form)
    const currentPassword = String(formData.get('current_password') ?? '')
    const newPassword = String(formData.get('new_password') ?? '')
    const confirmPassword = String(formData.get('confirm_password') ?? '')
    if (newPassword !== confirmPassword) {
      setPasswordState({ saving: false, error: '两次输入的新密码不一致。', success: '' })
      return
    }
    const limitError = textLimitError(currentPassword, { label: '当前密码', min: 1, max: PASSWORD_MAX_LENGTH })
      || textLimitError(newPassword, { label: '新密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH })
      || textLimitError(confirmPassword, { label: '确认新密码', min: 1, max: PASSWORD_MAX_LENGTH })
    if (limitError) {
      setPasswordState({ saving: false, error: limitError, success: '' })
      return
    }
    const operation = beginDialogOperation(passwordOperation.current, sessionEpoch.current)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      passwordOperation.current,
      operation,
      sessionEpoch.current,
    )
    setPasswordState({ saving: true, error: '', success: '' })
    try {
      await accountApi.changePassword(currentPassword, newPassword)
      // A late settle from the previous account must not reset the form or
      // post its success/error into the account that is signed in now.
      if (!isCurrentOperation()) return
      form.reset()
      setPasswordState({ saving: false, error: '', success: '密码已更新，其他会话已撤销。' })
      reloadSessions()
    } catch (error) {
      if (isCurrentOperation()) setPasswordState({ saving: false, error: formatUserFacingError(error, { prefix: '修改密码失败' }), success: '' })
    } finally {
      settleDialogOperation(passwordOperation.current, operation, sessionEpoch.current)
    }
  }

  return {
    reloadSessions,
    revokeOwnSession,
    revokeOtherSessions,
    changeOwnPassword,
  }
}
