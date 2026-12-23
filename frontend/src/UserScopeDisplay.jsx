import React, { useId, useRef, useState } from 'react'
import { ClipboardCheck } from 'lucide-react'
import { IconButton } from '@openuidev/react-ui/IconButton'
import {
  copyAccountId,
  describeScopeAssignment,
  shortenAccountId,
} from './user-scope-display.js'

export function AccountIdentityScopes({ identity }) {
  const roles = identity?.roles
  return <>
    <div><dt>语料范围</dt><dd>{describeScopeAssignment(roles, identity?.corpus_ids)}</dd></div>
    <div><dt>图谱范围</dt><dd>{describeScopeAssignment(roles, identity?.graph_scopes)}</dd></div>
  </>
}

export function AccountIdLine({ userId, username = '' }) {
  const feedbackId = useId()
  const copyRequestRef = useRef(0)
  const [copyState, setCopyState] = useState('idle')
  const fullId = typeof userId === 'string' ? userId.trim() : ''
  if (!fullId) return <div className="secondary-text">未提供账户 ID</div>
  const shortId = shortenAccountId(fullId)

  async function handleCopy() {
    const requestId = ++copyRequestRef.current
    setCopyState('copying')
    try {
      await copyAccountId(fullId)
      if (copyRequestRef.current !== requestId) return
      setCopyState('copied')
    } catch {
      if (copyRequestRef.current !== requestId) return
      setCopyState('failed')
    }
  }

  const feedback = copyState === 'copied'
    ? '已复制完整账户 ID。'
    : copyState === 'failed'
      ? '复制失败，请确认浏览器允许访问剪贴板。'
      : copyState === 'copying'
        ? '正在复制账户 ID…'
        : ''
  return <div className="secondary-text account-id-line">
    <code title={fullId}>{shortId}</code>
    <IconButton
      icon={<ClipboardCheck size={13} />}
      aria-label={username ? `复制 ${username} 的完整账户 ID` : '复制完整账户 ID'}
      title="复制完整账户 ID"
      variant="tertiary"
      disabled={copyState === 'copying'}
      aria-describedby={feedback ? feedbackId : undefined}
      onClick={handleCopy}
    />
    {feedback && <span
      id={feedbackId}
      className={`account-id-copy-state${copyState === 'failed' ? ' is-error' : ''}`}
      role={copyState === 'failed' ? 'alert' : 'status'}
    >
      {feedback}
    </span>}
  </div>
}

export function UserAccountIdentity({ user }) {
  const username = typeof user?.username === 'string' && user.username.trim()
    ? user.username.trim()
    : '未命名账户'
  return <>
    <strong>{username}</strong>
    <AccountIdLine userId={user?.user_id} username={username} />
  </>
}
