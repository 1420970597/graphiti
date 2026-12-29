// Regression guard for issue #386: frontend tests must verify behavior rather
// than asserting against production source text. Existing legacy source-contract
// tests are frozen in source-contract-baseline.json and should be converted to
// render/interaction tests when touched; new ones are rejected.

function callExpressionFrom(content, start, openParenIndex) {
  let depth = 0
  let quote = ''
  let escaped = false
  for (let index = openParenIndex; index < content.length; index += 1) {
    const character = content[index]
    if (quote) {
      if (escaped) escaped = false
      else if (character === '\\') escaped = true
      else if (character === quote) quote = ''
      continue
    }
    if (character === "'" || character === '"' || character === '`') {
      quote = character
    } else if (character === '(') {
      depth += 1
    } else if (character === ')') {
      depth -= 1
      if (depth === 0) return content.slice(start, index + 1)
    }
  }
  return content.slice(start)
}

const SOURCE_CONTRACT_REASONS = [
  {
    reason: 'reads production source with readFileSync/readFile',
    pattern: /\b(?:readFileSync|readFile)\s*\(/g,
    matches: (content, match) => {
      const openParenIndex = match.index + match[0].lastIndexOf('(')
      const call = callExpressionFrom(content, match.index, openParenIndex)
      return /(?:['"`][^'"`]*\bsrc\/|['"`]src['"`])/.test(call)
    },
  },
  {
    reason: 'reads production source through a read helper',
    pattern: /\b(?:read|readSource|loadSource)\s*\(\s*['"`][^'"`]*\bsrc\//g,
    matches: () => true,
  },
  {
    reason: 'imports the legacy app-source helper',
    pattern: /from\s+['"][^'"]*helpers\/app-source\.js['"]/g,
    matches: () => true,
  },
  {
    reason: 'imports production source as a raw string',
    pattern: /from\s+['"][^'"]*\bsrc\/[^'"]*\?raw['"]/g,
    matches: () => true,
  },
]

export function findSourceContractReasons(content) {
  const reasons = new Set()
  for (const rule of SOURCE_CONTRACT_REASONS) {
    rule.pattern.lastIndex = 0
    let match
    while ((match = rule.pattern.exec(content)) !== null) {
      if (rule.matches(content, match)) {
        reasons.add(rule.reason)
        break
      }
    }
  }
  return [...reasons]
}

export function compareSourceContractFiles(files, baselinePaths) {
  const baseline = new Set(baselinePaths)
  const violations = []
  const observed = new Set()
  for (const file of files) {
    const reasons = findSourceContractReasons(file.content)
    if (!reasons.length) continue
    observed.add(file.path)
    if (!baseline.has(file.path)) violations.push({ path: file.path, reasons })
  }
  const stale = baselinePaths.filter((path) => !observed.has(path))
  return { violations, stale }
}
