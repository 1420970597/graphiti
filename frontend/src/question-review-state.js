import { isRecord } from './api-data.js'
import { SAMPLE_QUESTION_MAX_LENGTH, textLimitError } from './input-limits.js'

function reviewRevision(item, index) {
  return {
    revision: Number.isInteger(item.revision) && item.revision > 0 ? item.revision : index + 1,
    previous_question: typeof item.previous_question === 'string' ? item.previous_question : '',
    question: typeof item.question === 'string' ? item.question : '',
    actor: typeof item.actor === 'string' ? item.actor : '',
    edited_at: typeof item.edited_at === 'string' ? item.edited_at : '',
    reason: typeof item.reason === 'string' ? item.reason : '',
  }
}

function reviewHistoryEntry(item) {
  return {
    status: typeof item.status === 'string' ? item.status : '',
    actor: typeof item.actor === 'string' ? item.actor : '',
    reviewed_at: typeof item.reviewed_at === 'string' ? item.reviewed_at : '',
    reason: typeof item.reason === 'string' ? item.reason : '',
  }
}

export function normalizeQuestionReview(sample) {
  const raw = isRecord(sample?.metadata?.question_review) ? sample.metadata.question_review : {}
  const currentQuestion = typeof sample?.question === 'string' ? sample.question : ''
  const rawOriginal = typeof raw.original_question === 'string' ? raw.original_question : ''
  const originalQuestion = rawOriginal.trim() ? rawOriginal : currentQuestion
  const revisions = Array.isArray(raw.revisions)
    ? raw.revisions.filter(isRecord).map(reviewRevision)
    : []
  const reviewHistory = Array.isArray(raw.review_history)
    ? raw.review_history.filter(isRecord).map(reviewHistoryEntry)
    : []
  return {
    locked: raw.locked === true,
    lockedBy: typeof raw.locked_by === 'string' ? raw.locked_by : '',
    lockedAt: typeof raw.locked_at === 'string' ? raw.locked_at : '',
    originalQuestion,
    edited: revisions.length > 0 || originalQuestion !== currentQuestion,
    revisions,
    reviewHistory,
  }
}

export function buildSampleQuestionUpdate({ question, currentQuestion, reason = '', locked = false }) {
  if (locked) throw new Error('问题已锁定，需先取消锁定后再编辑。')
  const trimmed = String(question ?? '').trim()
  if (!trimmed) throw new Error('问题不能为空。')
  const limitError = textLimitError(trimmed, {
    label: '问题',
    max: SAMPLE_QUESTION_MAX_LENGTH,
  })
  if (limitError) throw new Error(limitError)
  if (trimmed === String(currentQuestion ?? '').trim()) throw new Error('问题未发生变化。')
  const values = { question: trimmed }
  const trimmedReason = String(reason ?? '').trim()
  if (trimmedReason) values.reason = trimmedReason
  return values
}

export function buildSampleQuestionLockUpdate({ locked, reason = '' }) {
  const values = { locked: Boolean(locked) }
  const trimmedReason = String(reason ?? '').trim()
  if (trimmedReason) values.reason = trimmedReason
  return values
}
