import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const NGINX_CONF = readFileSync(new URL('../nginx.conf', import.meta.url), 'utf8')
const TRUSTED_PROXIES = readFileSync(new URL('../trusted-proxies.conf', import.meta.url), 'utf8')
const DOCKERFILE = readFileSync(new URL('../Dockerfile', import.meta.url), 'utf8')

function activeLines(text) {
  return text
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith('#'))
}

test('the web proxy includes the operator-mounted trusted-proxy snippet', () => {
  assert.match(NGINX_CONF, /^\s*include \/etc\/nginx\/snippets\/trusted-proxies\.conf;$/m)
  assert.match(
    DOCKERFILE,
    /^COPY trusted-proxies\.conf \/etc\/nginx\/snippets\/trusted-proxies\.conf$/m,
  )
})

test('the tracked trusted-proxy snippet is inert by default', () => {
  assert.deepEqual(activeLines(TRUSTED_PROXIES), [])
})

test('the API proxy forwards one X-Real-IP resolved by nginx', () => {
  assert.equal(NGINX_CONF.match(/proxy_set_header X-Real-IP/g).length, 1)
  assert.match(NGINX_CONF, /proxy_set_header X-Real-IP \$remote_addr;/)
  assert.match(NGINX_CONF, /proxy_set_header X-Forwarded-For "";/)
  assert.match(NGINX_CONF, /proxy_set_header X-Forwarded-Proto "";/)
})
