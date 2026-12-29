import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import test from 'node:test'

import {
  compareSourceContractFiles,
  findSourceContractReasons,
} from './helpers/source-contract-policy.js'

const TESTS_DIR = dirname(fileURLToPath(import.meta.url))
const POLICY_EXEMPT_PATHS = new Set([
  'source-contract-policy.test.js',
  'helpers/source-contract-policy.js',
])

function testJavaScriptFiles(directory) {
  const files = []
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const fullPath = join(directory, entry.name)
    if (entry.isDirectory()) {
      files.push(...testJavaScriptFiles(fullPath))
    } else if (/\.(?:js|mjs|cjs)$/.test(entry.name)) {
      const path = relative(TESTS_DIR, fullPath).split(sep).join('/')
      if (!POLICY_EXEMPT_PATHS.has(path)) {
        files.push({
          path,
          content: readFileSync(fullPath, 'utf8'),
        })
      }
    }
  }
  return files
}

test('source-contract scanner flags production source reads and allows behavior or config imports', () => {
  const flagged = [
    "const source = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')",
    "const source = readFileSync(new URL('../src/api-data.js', import.meta.url), 'utf8')",
    "const source = read('../../src/main.jsx')",
    "import { workspaceSource } from './helpers/app-source.js'",
    "import rawMain from '../src/main.jsx?raw'",
  ]
  for (const content of flagged) {
    assert.ok(findSourceContractReasons(content).length > 0, content)
  }

  const allowed = [
    "import { normalizeSessionList } from '../src/api-data.js'",
    "const nginx = readFileSync(new URL('../nginx.conf', import.meta.url), 'utf8')",
    "const dockerfile = readFileSync(new URL('../Dockerfile', import.meta.url), 'utf8')",
    "const fixture = readFileSync(new URL('./fixtures/sample.json', import.meta.url), 'utf8')",
  ]
  for (const content of allowed) {
    assert.deepEqual(findSourceContractReasons(content), [], content)
  }
})

test('source-contract comparison reports new violations and obsolete baseline entries', () => {
  const files = [
    { path: 'legacy.test.js', content: "readFileSync(new URL('../src/main.jsx', import.meta.url))" },
    { path: 'new.test.js', content: "readFileSync(new URL('../src/page.jsx', import.meta.url))" },
    { path: 'behavior.test.js', content: "import '../src/api-data.js'" },
  ]
  const result = compareSourceContractFiles(files, ['legacy.test.js', 'removed.test.js'])
  assert.deepEqual(result.violations.map((item) => item.path), ['new.test.js'])
  assert.deepEqual(result.stale, ['removed.test.js'])
})

test('frontend tests do not add new production source-contract tests', () => {
  const baseline = JSON.parse(
    readFileSync(new URL('./source-contract-baseline.json', import.meta.url), 'utf8'),
  )
  const files = testJavaScriptFiles(TESTS_DIR)
  const result = compareSourceContractFiles(files, baseline)
  assert.deepEqual(
    result.violations,
    [],
    'Replace source-text assertions with render or interaction tests (issue #386).',
  )
})

test('the frozen source-contract baseline has no obsolete entries', () => {
  const baseline = JSON.parse(
    readFileSync(new URL('./source-contract-baseline.json', import.meta.url), 'utf8'),
  )
  const files = testJavaScriptFiles(TESTS_DIR)
  const result = compareSourceContractFiles(files, baseline)
  assert.deepEqual(
    result.stale,
    [],
    'Remove converted tests from source-contract-baseline.json so the false-green surface only shrinks.',
  )
})
