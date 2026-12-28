import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES } from '../src/document-formats.js'

const NGINX_CONF = readFileSync(new URL('../nginx.conf', import.meta.url), 'utf8')
const MIB = 1024 * 1024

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

function size(value) {
  const match = /^(\d+)([kKmMgG]?)$/.exec(value.trim())
  assert.ok(match, `unsupported nginx size ${value}`)
  const factors = { '': 1, k: 1024, m: 1024 ** 2, g: 1024 ** 3 }
  return Number(match[1]) * factors[match[2].toLowerCase()]
}

test('the web upload route admits the per-file limit plus multipart overhead', () => {
  const apiBlock = block(NGINX_CONF, 'location /api/ {')
  const uploadBlock = block(apiBlock, 'location = /api/v1/documents {')
  const uploadCap = size(/client_max_body_size\s+(\S+);/.exec(uploadBlock)[1])

  assert.ok(uploadCap > DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
  assert.ok(uploadCap - DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES <= 2 * MIB)
  assert.match(uploadBlock, /proxy_request_buffering off;/)
  assert.match(uploadBlock, /proxy_pass http:\/\/business-api:8000;/)
  assert.equal(NGINX_CONF.match(/proxy_request_buffering/g).length, 1)
})

test('other routes keep the per-file limit as their whole-request cap', () => {
  const serverCap = size(/client_max_body_size\s+(\S+);/.exec(NGINX_CONF)[1])
  assert.equal(serverCap, DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
})
