import assert from 'node:assert/strict'
import { after, test } from 'node:test'

const previousTimeZone = process.env.TZ
process.env.TZ = 'Asia/Shanghai'
const {
  formatDisplayDate,
  formatDisplayDateTime,
  formatDisplayTime,
} = await import('../src/date-format.js')

after(() => {
  if (previousTimeZone === undefined) {
    delete process.env.TZ
  } else {
    process.env.TZ = previousTimeZone
  }
})

test('formats local zh-CN dates, times, and full timestamps with seconds', () => {
  assert.equal(formatDisplayDate('2026-12-21T16:00:00Z'), '2026年12月22日')
  assert.equal(formatDisplayTime('2026-12-21T16:00:00Z'), '00:00:00')
  assert.equal(formatDisplayDateTime('2026-12-21T16:00:00Z'), '2026年12月22日 00:00:00')
  assert.equal(formatDisplayDate('2026-12-22'), '2026年12月22日')
  assert.equal(formatDisplayTime('2026-12-22'), '00:00:00')
  assert.equal(formatDisplayDateTime('2026-12-22'), '2026年12月22日 00:00:00')

  const localMoment = new Date(2026, 11, 22, 9, 8, 7)
  const serverTimestamp = localMoment.toISOString()
  assert.equal(formatDisplayDate(localMoment), '2026年12月22日')
  assert.equal(formatDisplayTime(localMoment), '09:08:07')
  assert.equal(formatDisplayDateTime(localMoment), '2026年12月22日 09:08:07')
  assert.equal(formatDisplayDateTime(serverTimestamp), '2026年12月22日 09:08:07')
  assert.equal(serverTimestamp, localMoment.toISOString())

  const earlier = formatDisplayDateTime('2026-12-22T06:05:09Z')
  const later = formatDisplayDateTime('2026-12-22T06:05:10Z')
  assert.equal(earlier, '2026年12月22日 14:05:09')
  assert.equal(later, '2026年12月22日 14:05:10')
  assert.notEqual(earlier, later)
})

test('safely handles absent and invalid timestamps without rendering Invalid Date', () => {
  for (const value of [null, undefined, '', '   ', new Date('invalid'), NaN]) {
    assert.equal(formatDisplayDate(value), '')
    assert.equal(formatDisplayTime(value), '')
    assert.equal(formatDisplayDateTime(value), '')
  }
  assert.equal(formatDisplayDate('not-a-date'), 'not-a-date')
  assert.equal(formatDisplayTime('not-a-date'), '')
  assert.equal(formatDisplayDateTime('not-a-date'), 'not-a-date')
  assert.doesNotMatch(formatDisplayDateTime(new Date('invalid')), /Invalid Date/)
})
