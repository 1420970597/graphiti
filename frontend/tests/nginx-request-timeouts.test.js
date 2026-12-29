import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const NGINX_CONF = readFileSync(new URL('../nginx.conf', import.meta.url), 'utf8')
const API_SOURCE = readFileSync(new URL('../src/api.js', import.meta.url), 'utf8')

function block(text, header) {
  const start = text.indexOf(header)
  assert.notEqual(start, -1, header)
  const opening = text.indexOf('{', start)
  let depth = 0
  for (let index = opening; index < text.length; index += 1) {
    if (text[index] === '{') depth += 1
    else if (text[index] === '}') {
      depth -= 1
      if (depth === 0) return text.slice(start, index + 1)
    }
  }
  throw new Error(`unbalanced nginx block ${header}`)
}

function directiveValue(blockText, name) {
  const match = new RegExp(`^\\s*${name}\\s+([^;]+);\\s*$`, 'm').exec(blockText)
  assert.ok(match, `missing nginx directive ${name}`)
  return match[1].trim()
}

function nginxMilliseconds(value) {
  const match = /^(\d+)(ms|s|m|h)?$/.exec(value.trim())
  assert.ok(match, `unsupported nginx duration ${value}`)
  const factors = { '': 1, ms: 1, s: 1000, m: 60_000, h: 3_600_000 }
  return Number(match[1]) * factors[match[2] ?? '']
}

function sourceMilliseconds(source, name) {
  const match = new RegExp(`const ${name} = ([^\\n]+)`).exec(source)
  assert.ok(match, `missing frontend constant ${name}`)
  const expression = match[1].replace(/\/\/.*$/, '').trim()
  assert.match(expression, /^[0-9_\s*]+$/)
  return expression
    .split('*')
    .reduce((total, factor) => total * Number(factor.replaceAll('_', '').trim()), 1)
}

test('nginx API timeouts stay above the frontend long-request budget', () => {
  const longRequestBudget = sourceMilliseconds(API_SOURCE, 'LONG_REQUEST_TIMEOUT_MS')
  const apiBlock = block(NGINX_CONF, 'location /api/ {')
  const uploadBlock = block(apiBlock, 'location = /api/v1/documents {')
  const parentBlock = apiBlock.replace(uploadBlock, '')

  for (const directive of ['proxy_read_timeout', 'proxy_send_timeout']) {
    const timeout = nginxMilliseconds(directiveValue(parentBlock, directive))
    assert.ok(
      timeout > longRequestBudget,
      `${directive} ${timeout}ms must exceed frontend long budget ${longRequestBudget}ms`,
    )
  }
  const serverBodyTimeout = nginxMilliseconds(directiveValue(NGINX_CONF, 'client_body_timeout'))
  assert.ok(
    serverBodyTimeout > longRequestBudget,
    `client_body_timeout ${serverBodyTimeout}ms must exceed frontend long budget ${longRequestBudget}ms`,
  )
})

test('nginx upload route timeouts stay above the frontend upload budget cap', () => {
  const uploadBudgetCap = sourceMilliseconds(API_SOURCE, 'UPLOAD_TIMEOUT_MAX_MS')
  const apiBlock = block(NGINX_CONF, 'location /api/ {')
  const uploadBlock = block(apiBlock, 'location = /api/v1/documents {')

  for (const directive of ['client_body_timeout', 'proxy_read_timeout', 'proxy_send_timeout']) {
    const timeout = nginxMilliseconds(directiveValue(uploadBlock, directive))
    assert.ok(
      timeout > uploadBudgetCap,
      `${directive} ${timeout}ms must exceed frontend upload cap ${uploadBudgetCap}ms`,
    )
  }
})
