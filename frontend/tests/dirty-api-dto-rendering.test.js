import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let OverviewRecentDocuments

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'dirty-api-dto-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    server: { middlewareMode: true, watch: null },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ OverviewRecentDocuments } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = workspaceSource

test('a dirty document DTO renders a safe format label instead of throwing', () => {
  const markup = renderToStaticMarkup(React.createElement(OverviewRecentDocuments, {
    documents: [
      {
        document_id: 'doc-1',
        title: '合成文档',
        file_name: 'synthetic.pdf',
        corpus_id: 'corpus-a',
        source_format: 42,
        page_count: 'many',
        source_block_count: null,
        ingest_status: 'completed',
      },
      {
        document_id: 'doc-2',
        title: '旧数据',
        file_name: 'legacy.txt',
        corpus_id: 'corpus-b',
        source_format: 'custom',
        page_count: 0,
        source_block_count: 2,
      },
    ],
    jobs: [],
    submittingIds: new Set(),
  }))

  assert.match(markup, /未知格式/)
  assert.match(markup, /CUSTOM · 2 个结构块/)
  assert.match(markup, /合成文档/)
  assert.match(markup, /旧数据/)
})

test('page renderers read the crash-prone API fields through normalizers', () => {
  assert.doesNotMatch(mainSource, /source_format\.toUpperCase\(\)/)
  assert.doesNotMatch(mainSource, /reward\.total\.toFixed\(/)
  assert.doesNotMatch(mainSource, /sample\.completions\.map\(\(item\) => item\.reward\.total\)/)
  assert.doesNotMatch(mainSource, /user\.roles\.map\(/)
  assert.doesNotMatch(mainSource, /setGraphResults\(result\)/)

  assert.match(mainSource, /documentSourceFormatLabel\(document\.source_format\)/)
  assert.match(mainSource, /formatRewardScore\(item\.reward\)/)
  assert.match(mainSource, /formatBestCompletionReward\(sample\.completions\)/)
  assert.match(mainSource, /normalizeRoleList\(user\.roles\)/)
  assert.match(mainSource, /normalizeRoleList\(roles\)/)
  assert.match(mainSource, /normalizeGraphSearchResult\(result\)/)
})
