import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const NGINX_CONF = readFileSync(new URL('../nginx.conf', import.meta.url), 'utf8')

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

function cacheControl(text) {
  const match = /add_header Cache-Control\s+("[^"]+"|\S+);/.exec(text)
  assert.ok(match, 'Cache-Control header')
  return match[1].replaceAll('"', '')
}

test('content-hashed build assets stay immutable', () => {
  assert.equal(
    cacheControl(block(NGINX_CONF, 'location /assets/ {')),
    'public, max-age=31536000, immutable',
  )
})

test('the SPA shell is revalidated instead of cached', () => {
  assert.equal(cacheControl(block(NGINX_CONF, 'location = /index.html {')), 'no-cache')
})

test('root static files get a short cache while other paths stay revalidated', () => {
  const map = block(NGINX_CONF, 'map $uri $root_static_cache_control {')
  assert.match(map, /default "no-cache";/)
  assert.doesNotMatch(map, /immutable/)

  const rule = /~(\S+)\s+"public, max-age=(\d+)";/.exec(map)
  assert.ok(rule, 'root static cache rule')
  const maxAge = Number(rule[2])
  assert.ok(maxAge > 0 && maxAge <= 3600, `short max-age expected, got ${maxAge}`)

  const rootStatic = new RegExp(rule[1])
  assert.ok(rootStatic.test('/favicon.svg'))
  assert.ok(rootStatic.test('/manifest.webmanifest'))
  assert.ok(!rootStatic.test('/assets/app.js'))
  assert.ok(!rootStatic.test('/api/v1/items'))
  assert.ok(!rootStatic.test('/workspace/scenarios/42'))
})

test('the SPA location applies the cache policy and keeps the shell fallback', () => {
  const spa = block(NGINX_CONF, 'location / {')
  assert.match(spa, /try_files \$uri \$uri\/ \/index\.html;/)
  assert.match(spa, /include \/etc\/nginx\/snippets\/security-headers\.conf;/)
  assert.match(spa, /add_header Cache-Control \$root_static_cache_control;/)
})

test('API responses are not gzipped by the web proxy', () => {
  assert.doesNotMatch(block(NGINX_CONF, 'location /api/ {'), /\bgzip\b/)
})
