// The workspace shell keeps AppContent in main.jsx while page bodies live in
// lazily loaded modules. Source-contract tests still need to inspect the page
// markup next to the shell, so this helper rebuilds the virtual AppContent
// source by re-inserting each page body at its original location.
import { readFileSync } from 'node:fs'

function read(relativePath) {
  return readFileSync(new URL(relativePath, import.meta.url), 'utf8')
}

function pageBody(file) {
  const lines = read(`../../src/pages/${file}.jsx`).split('\n')
  const lastAppBlock = lines.map((line) => line.trim()).lastIndexOf('} = app')
  if (lastAppBlock < 0) throw new Error(`missing app destructuring in ${file}`)
  const bodyLines = lines.slice(lastAppBlock + 1)
  while (bodyLines.length && bodyLines[bodyLines.length - 1].trim() === '') bodyLines.pop()
  if (bodyLines[bodyLines.length - 1] === '}') bodyLines.pop()
  while (bodyLines.length && bodyLines[0].trim() === '') bodyLines.shift()
  return bodyLines.map((line) => (line ? `  ${line}` : line)).join('\n')
}

function renderFunction(name, file) {
  return `  function ${name}() {\n${pageBody(file)}\n  }\n`
}

function insertBefore(source, marker, block) {
  const index = source.indexOf(marker)
  if (index < 0) throw new Error(`missing insertion marker: ${marker}`)
  return `${source.slice(0, index)}${block}\n${source.slice(index)}`
}

let source = read('../../src/main.jsx')
source = insertBefore(
  source,
  '  function renderAccount() {',
  [
    renderFunction('renderScenarios', 'scenarios-page'),
    renderFunction('renderDocuments', 'documents-page'),
    renderFunction('renderGeneration', 'generation-page'),
    renderFunction('renderReview', 'review-page'),
    renderFunction('renderExports', 'exports-page'),
  ].join(''),
)

export const workspaceSource = source
export const mainSource = read('../../src/main.jsx')
export const documentsPageSource = read('../../src/pages/documents-page.jsx')
export const generationPageSource = read('../../src/pages/generation-page.jsx')
export const exportsPageSource = read('../../src/pages/exports-page.jsx')
