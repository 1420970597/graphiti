import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8')
const mainSource = read('../src/main.jsx')
const viteConfig = read('../vite.config.js')
const documentsPage = read('../src/pages/documents-page.jsx')
const generationPage = read('../src/pages/generation-page.jsx')
const exportsPage = read('../src/pages/exports-page.jsx')
const graphNeighborhood = read('../src/GraphNeighborhood.jsx')

test('the workspace shell imports the heavy pages through route loaders', () => {
  assert.match(mainSource, /documents: \(\) => import\('\.\/pages\/documents-page\.jsx'\)/)
  assert.match(mainSource, /generation: \(\) => import\('\.\/pages\/generation-page\.jsx'\)/)
  assert.match(mainSource, /exports: \(\) => import\('\.\/pages\/exports-page\.jsx'\)/)
  assert.doesNotMatch(mainSource, /from '\.\/pages\//)
})

test('lazy page modules default-export render functions', () => {
  assert.match(documentsPage, /export default function renderDocumentsPage\(app\)/)
  assert.match(generationPage, /export default function renderGenerationPage\(app\)/)
  assert.match(exportsPage, /export default function renderExportsPage\(app\)/)
})

test('the documents page owns the graph view while cytoscape stays demand-loaded', () => {
  assert.match(documentsPage, /from '\.\.\/GraphNeighborhood\.jsx'/)
  assert.match(graphNeighborhood, /import\('cytoscape'\)/)
  assert.doesNotMatch(graphNeighborhood, /from 'cytoscape'/)
})

test('code splitting is real instead of a raised chunk warning threshold', () => {
  assert.doesNotMatch(viteConfig, /chunkSizeWarningLimit/)
  assert.doesNotMatch(viteConfig, /manualChunks\(\)\s*\{\s*return 'index'/)
})
