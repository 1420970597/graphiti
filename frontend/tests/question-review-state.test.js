import assert from 'node:assert/strict'
import test from 'node:test'

import {
  buildSampleQuestionLockUpdate,
  buildSampleQuestionUpdate,
  normalizeQuestionReview,
} from '../src/question-review-state.js'
import { SAMPLE_QUESTION_MAX_LENGTH } from '../src/input-limits.js'

test('normalizes legacy and edited question review metadata for the queue and detail', () => {
  assert.deepEqual(normalizeQuestionReview({ question: 'Legacy question?' }), {
    locked: false,
    lockedBy: '',
    lockedAt: '',
    originalQuestion: 'Legacy question?',
    edited: false,
    revisions: [],
    reviewHistory: [],
  })

  const review = normalizeQuestionReview({
    question: 'Edited question?',
    metadata: {
      question_review: {
        version: 'question-review.v1',
        original_question: 'Original question?',
        locked: true,
        locked_by: 'reviewer-a',
        locked_at: '2026-12-29T08:00:00+00:00',
        revisions: [
          {
            revision: 1,
            previous_question: 'Original question?',
            question: 'Edited question?',
            actor: 'reviewer-a',
            edited_at: '2026-12-29T07:00:00+00:00',
            reason: 'Clarify scope',
          },
          'dirty',
          { question: 'Second edit?' },
        ],
        review_history: [
          {
            status: 'approved',
            actor: 'reviewer-b',
            reviewed_at: '2026-12-29T09:00:00+00:00',
            reason: 'Checked',
          },
          { status: 'rejected' },
          null,
        ],
      },
    },
  })

  assert.equal(review.locked, true)
  assert.equal(review.originalQuestion, 'Original question?')
  assert.equal(review.edited, true)
  assert.deepEqual(review.revisions.map((revision) => revision.revision), [1, 2])
  assert.equal(review.revisions[1].question, 'Second edit?')
  assert.equal(review.revisions[1].actor, '')
  assert.deepEqual(review.reviewHistory.map((entry) => entry.status), ['approved', 'rejected'])
  assert.equal(review.reviewHistory[0].reason, 'Checked')
})

test('builds question edits with client-side permission, blank, length, and no-op checks', () => {
  assert.equal(SAMPLE_QUESTION_MAX_LENGTH, 50_000)
  assert.deepEqual(buildSampleQuestionUpdate({
    question: '  Revised question?  ',
    currentQuestion: 'Original question?',
    reason: '  Clarify scope  ',
  }), { question: 'Revised question?', reason: 'Clarify scope' })
  assert.deepEqual(buildSampleQuestionUpdate({
    question: 'Revised question?',
    currentQuestion: 'Original question?',
  }), { question: 'Revised question?' })

  assert.throws(() => buildSampleQuestionUpdate({
    question: 'Revised?',
    currentQuestion: 'Original?',
    locked: true,
  }), /已锁定/)
  assert.throws(() => buildSampleQuestionUpdate({
    question: '   ',
    currentQuestion: 'Original?',
  }), /不能为空/)
  assert.throws(() => buildSampleQuestionUpdate({
    question: 'x'.repeat(SAMPLE_QUESTION_MAX_LENGTH + 1),
    currentQuestion: 'Original?',
  }), /最多 50000 个字符/)
  assert.throws(() => buildSampleQuestionUpdate({
    question: '  Original?  ',
    currentQuestion: 'Original?',
  }), /未发生变化/)
  assert.equal(
    buildSampleQuestionUpdate({
      question: '😀'.repeat(SAMPLE_QUESTION_MAX_LENGTH),
      currentQuestion: 'Original?',
    }).question.length,
    SAMPLE_QUESTION_MAX_LENGTH * 2,
  )
})

test('builds question lock updates without inventing a blank reason', () => {
  assert.deepEqual(buildSampleQuestionLockUpdate({ locked: true, reason: '  ' }), { locked: true })
  assert.deepEqual(buildSampleQuestionLockUpdate({ locked: false, reason: 'Done' }), {
    locked: false,
    reason: 'Done',
  })
})
