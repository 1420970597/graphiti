# Graphiti business frontend

This React 19 browser application is the modular business workspace. Operational pages use pinned OpenUI React
controls (`@openuidev/react-ui@0.20.6`) in standard React pages, including generation; the OpenUI Lang `Renderer` is
not mounted or required (the API returns no Lang messages). `@openuidev/react-lang@1.3.0` and `zod@4.6.7` stay
pinned as peers of `@openuidev/react-ui` (`zod` also anchors the shared override), while `@openuidev/react-headless`
and `zustand` are installed only as peer resolutions of `@openuidev/react-ui` from the lockfile. Page layout, role
visibility, and accessibility conventions are in the
[UI design guide](../spec/business_ui.md). Upstream framework links
([repository](https://github.com/getzep/graphiti), [documentation](https://help.getzep.com/graphiti),
[paper](https://arxiv.org/abs/2501.13956)) describe Graphiti, not this authenticated application.

## Run and test

Follow the [root Quick start](../README.md#quick-start-development) for `.llm_config`, bootstrap credentials, and
starting the development stack:

```sh
docker compose -f docker-compose.dev.yml --profile integration up --build -d \
  neo4j business-api business-worker web-dev
```

The Vite server listens on `0.0.0.0:5173` (Docker host `http://<host-address>:5173`) for authorized hosts and
networks; `/api` proxies to `business-api`, including login, bearer sessions, and all authenticated requests, so
restrict 5173 to trusted networks with a host firewall instead of relying on the API's loopback `127.0.0.1:8010`
port. The development `web-dev` container runs as root, installs from the lockfile with `npm ci` on startup, and keeps
`node_modules` in the named `frontend_node_modules` volume so root-owned dependencies are not written into the host
checkout. Development Compose uses the `graphiti` project name, which must not be reused for a business
deployment. Log in with username and password; there is no static development token. Run isolated lockfile, lint,
backend, and frontend checks with the [root container test script](../README.md#develop-and-test-in-containers). For
frontend tests and build without overwriting bind-mounted `node_modules` or `dist`:

```sh
docker compose -f docker-compose.dev.yml run --rm -T --no-deps \
  -v /workspace/frontend/node_modules -v /workspace/frontend/dist \
  web-dev sh -ec 'npm ci && npm test && npm run build'
```

Build the production static image from the pinned lockfile with `docker build -t graphiti-business-ui .` in this
directory.

## Deep links and navigation

Workspace routes live in the hash (`#documents`, `#review`, …). The documents workspace also persists its fixed tab
selection (`#documents?tab=entities`, `#documents?tab=profile`) so refresh and back/forward restore it; only that enum
is serialized. Search text, corpus/graph scope ids, selected documents or relations, page offsets, open dialogs, and
session credentials stay in memory and are intentionally not written to the URL. Navigation links keep native browser
behavior for modified and middle clicks, each workspace page exposes a skip link to the main landmark, and the
document title follows the active route.

## Connected workflows

**Documents and confirmation.** Register and list PDF, DOC, DOCX, TXT, Markdown, and HTML/HTM while keeping source
authorization, corpus/graph scope, and file hash visible. Choose newline-first or sentence-first chunking in the
upload form or document detail, preview the profile before ingestion with length statistics and an anomaly-only
filter, then apply it; parameter, strategy, or source changes and ingestion start invalidate previews, and
configuration locks once ingestion begins. Unresolved PDF pages are listed by page number. Selecting one or more
pages for OCR/image enrichment asks for confirmation and submits a queued page-enrichment job before sending those
pages' extracted text and page images to the server-side vision model (the direct single-page enrich API remains
synchronous). Ingestion with unresolved pages asks separately and explicitly confirms ingesting only the currently
extracted text; already extracted text remains included, while content not yet recognized is excluded. In the
document list, roles with document write access can submit 写入图谱 for a parsed document whose ingest status is
`not_started` or `failed` only when no active `document_ingest` job exists for that document. Terminal failed or
cancelled job history stays available under 处理记录, does not replace the current document status or block
resubmission, and an active job takes precedence with its progress and cancel control (for writers) while hiding
写入图谱. On the overview, 可入图文档 counts only eligible parsed documents without unresolved pages or an active
ingestion, actionable ingest failures are counted separately as 入库失败文档, and recent-document status follows the
same active-job/document precedence. Writers get a 重试写入图谱 entry on failed overview rows that reuses the
existing confirmation, session, idempotency, and job-tracking flow; read-only roles see the failed state without a
retry control.

**Generation and zero samples.** Generation snapshots a published scenario template, creates a server task, and reads
authorized tasks. The task form can select published and enabled think-step or answer-style templates from the
versioned generation template registry (or fall back to inline custom template fields); the payload pins exact
template IDs and versions for immutable job/sample snapshots. A “生成模板” tab lists role-visible template versions
and supports create/new version, submit for review, reviewer approve/reject with a required rejection note, publish,
and deactivate/reactivate actions; management controls are gated by role while the server enforces authorization and
scope checks. A generation job can end `succeeded` with a failed business result and no samples: show 处理失败
with the mapped stop reason, preserve configured-goal coverage without candidate fact labels, store no samples, and
keep them out of review. Metrics distinguish 有效候选数, 二次检索证据, and 已入库样本, showing 不可用 when unavailable.

**Review and export.** Review uses persisted samples and evidence. The queue filters by review status, search, and
question lock, and shows lock/revision markers. Reviewers can edit the question and lock or unlock it through the
backend-gated question endpoints: edits keep the original generated question, per-revision before/after history, and
review history, reset the sample to needs_review, clear stale preference pairs, and remain blocked while locked or
returned. Non-review roles see the question and evidence read-only with an explicit permission note. Teacher scoring
submits 2–20 candidate answers with a versioned rubric to the configured teacher model; teacher scores do not replace
explicit human approval or rejection. DPO choices pair two distinct scored candidates and require a review reason on
approval; ordinary single-turn SFT approval requires explicit human review, not a preference pair or teacher-scored
candidates, and rejection requires a reason. Export preview and creation recheck provenance, approval, schema, and
source policy; existing archive downloads check manifest visibility, disabled sources, revocation, expiry, and file
SHA-256 without re-running sample validation.

**Evidence and provenance.** Relation details show short excerpts and collapse multiple locators; full chunks load on
explicit request with loading, error/stale, and retry states and stale-response guards, and PDF page images load on
request. The relation review dialog loads full chunks and its initial page image immediately; sample details keep
returned excerpts without full-chunk loading. Counts distinguish `1 条来源证据`, `N 个片段 · M 份文档`, and same-file
registrations `N 个片段 · M 次登记 · K 份文件`; same-title documents stay separate, shared-node labels
(`跨文档共享节点`, `N 份文档`) note that sharing is not multi-book confirmation, and imperfect legacy metadata
degrades conservatively.

**Graph search.** The graph scope/query form, result summary, graph, relation evidence, and review controls share one
view. First use, loading, failure, empty results, and repeat searches keep the form and results feedback on the same
page so a query can be revised and resubmitted without switching tabs; scope changes and session resets still clear
prior results, and stale responses are ignored.

**Graph extraction profiles.** The 抽取配置 tab defaults to a concise summary of saved entity/relationship counts, custom instructions, current version, pinned/locked state, and when the scope's configuration should be changed; the advanced JSON-array and instruction editor stays collapsed. SHA-256 digests render shortened on screen, while the keyboard-accessible copy control copies the full hash and shows visible success or failure feedback tied to the active scope/version/session, so late clipboard results cannot leak across scopes or versions. Summary, hash, lock state, editable draft, and submission stay bound to the loaded current scope; changing, clearing, loading, or failing a scope hides and clears the previous scope's profile instead of allowing stale copy or save actions, while same-scope refresh keeps its existing update behavior. Administrators keep version-creation controls only on unlocked scopes, read-only and locked scopes remain non-editable, and profile version/pinning behavior is unchanged.

**Graph and mobile controls.** Selecting a relation shows a readable 14px wrapping row below the canvas
(`source → relation → target`) and highlights its edge without moving the graph or page. The 关联视图缩放 buttons
have Chinese accessible names and visible focus, zoom around the selected entity, relation midpoint, or viewport
center within the graph's zoom limits, and zoom in from a thumbnail to at least 1.2; 适应画布 fits all content and
重置视图 clears focus and refits. On narrow screens, document titles wrap in the scrollable table, and 查看详情 opens
the document detail drawer full-screen. Implementation is in [GraphNeighborhood.jsx](src/GraphNeighborhood.jsx),
[graph-neighborhood-layout.js](src/graph-neighborhood-layout.js), [styles.css](src/styles.css), and
[main.jsx](src/main.jsx).

**Sessions, roles, and limits.** Login stores only a bearer session token in `sessionStorage`; no model credentials
are in the browser. The production web container adds a Content-Security-Policy (`default-src 'self'`, `script-src
'self'`, `style-src 'self' 'unsafe-inline'`, `img-src 'self' blob:`, `connect-src 'self'`, `object-src`/`frame-src`/
`worker-src 'none'`, `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
`Referrer-Policy: no-referrer`, and a restrictive Permissions-Policy from
[security-headers.conf](security-headers.conf); that file is included in every location that declares its own
`add_header` because nginx 1.27 drops inherited headers at such levels. The business API sends the same framing,
referrer, nosniff and cache headers on its own responses; the web proxy hides those upstream copies and emits
the policy headers once. `'unsafe-inline'` styles remain because
OpenUI and cytoscape inject `<style>` elements and Radix uses style attributes. The token stays in `sessionStorage`
until the API can issue an `HttpOnly`, `Secure`, `SameSite` session cookie with CSRF protection, server-side
logout/expiry, and a migration path for existing sessions; it survives reloads in one tab, is readable by any script
in the page, and disappears when the tab closes, while the CSP only reduces what such a script could load. Role
visibility and server enforcement are described in the [UI design guide](../spec/business_ui.md) and [Roles and
API](../README.md#roles-and-api). Job tracking stays in session memory: after identity confirmation the workspace fetches the latest up to 100 authorized server jobs, clears the
legacy browser job cache, and ignores late responses after logout or account changes. New jobs tracked during the
current login do not push known `queued`, `running`, or `retry_wait` jobs out of the retained list; terminal jobs
outside the 100-job window are pruned. A refresh does not guarantee restoring jobs outside the API window or local
temporary context. The overview shows only the latest 5 jobs, and document-list 处理记录 history reflects the latest
matching job among the jobs actually loaded. Cases above 100 jobs are frontend unit tests; browser verification covers
only two documents in two scopes, not large-scale behavior. Generation, teacher scoring, and export confirm before
submitting content. Detailed API behavior and failure logic are in the [module contracts](../spec/business_module_contracts.md),
[validation record](../spec/document_graph_validation.md), and root
[Limits and validation status](../README.md#limits-and-validation-status). Multi-turn generation and dataset quality
evaluation remain future work; these notes describe current source behavior, not full-site browser, keyboard, or
cross-device acceptance.
