# Graphiti Business Data Preparation Application (B/S)

This repository contains a browser/server (B/S) application for preparing traceable LLM training data from documents
and configured scenarios, built on the [upstream Graphiti framework](https://github.com/getzep/graphiti). It implements
part of the [training-data preparation requirements](spec/llm_training_data_preparation_requirements.md); first-phase
requirements and production acceptance are not complete. Licensed under [Apache License 2.0](LICENSE).

Upstream attribution: Graphiti is developed by Zep and contributors at
[getzep/graphiti](https://github.com/getzep/graphiti) ([documentation](https://help.getzep.com/graphiti),
[paper](https://arxiv.org/abs/2501.13956), [Zep](https://www.getzep.com)). The upstream framework material and
reference REST/MCP notes are retained below and are separate from this authenticated B/S application.

## Quick start (development)

Application services and checks run in Docker containers. If `.llm_config` already exists, leave it unchanged: it is
gitignored and may contain real provider credentials. Create it from the sample only when absent, restrict it to the
owner, then edit it with your provider credentials and model identifiers:

```sh
if [ ! -e .llm_config ]; then
  cp .llm_config.example .llm_config
  chmod 600 .llm_config
fi
```

Compose delivers `.llm_config` through `env_file` and parses it with its dotenv parser, not as a shell script.
Single-quote values containing `$`, `#`, spaces, or quotes (see
[Environment values, quoting, and optional settings](#environment-values-quoting-and-optional-settings)).

Set `BUSINESS_AUTH_BOOTSTRAP_USERNAME` and `BUSINESS_AUTH_BOOTSTRAP_PASSWORD` in an untracked root `.env` file or the
environment before starting a new development database. Use a unique password of at least 12 characters. Compose parses
the root `.env` as dotenv too, so single-quote values containing `$`, `#`, spaces, or quotes (see
[Environment values, quoting, and optional settings](#environment-values-quoting-and-optional-settings)). These values
are used only while the user database is empty; manage later accounts in the application. Development Compose keeps its
existing default project name (`graphiti` in this checkout); do not use that project name for the business deployment.

```sh
docker compose -f docker-compose.dev.yml --profile integration up --build -d \
  neo4j business-api business-worker web-dev
```

Open `http://localhost:5173/` (or `http://<host-address>:5173/` for authorized hosts/networks). The Vite proxy also
forwards login, bearer sessions, and all authenticated `/api` traffic, so restrict 5173 to trusted networks with a
host firewall; the development API's direct port stays loopback-only at `127.0.0.1:8010`. The
root `docker-compose.yml`, reference `server/` REST API, and `mcp_server/` are not part of this authenticated
application's runtime or deployment topology.

## Architecture and capabilities

The application is a modular monolith with document/dataset core modules, versioned FastAPI `/api/v1` routes, a
React/OpenUI frontend, a SQLite-backed job queue and worker, and Neo4j, deployed as separate web, API, worker, and Neo4j
containers. Graph ingestion concurrency per graph defaults to 4 units (1–64 via
`BUSINESS_GRAPH_INGESTION_WINDOW`); worker concurrency defaults to 4 jobs (1–16 via `BUSINESS_WORKER_CONCURRENCY`);
batch page enrichment defaults to 2 concurrent pages (1–4 via `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY`). Direct
single-page enrichment
(`POST /api/v1/documents/{document_id}/pages/{page_number}/enrich`), document registration/parsing, teacher scoring,
and dataset export preview/export run synchronously in API requests. Document registration bounds its own per-process
staging, parsing, chunking, and synchronous metadata persistence to one concurrent request, stages bounded chunks into
`BUSINESS_STORAGE_PATH` with incremental SHA-256, atomically publishes the exact staged file, and saves the document
manifest and chunks to SQLite before responding; PDF, DOCX, and DOC use file-backed parsers, while TXT, HTML, Markdown,
and byte-only custom adapters still materialize document bytes inside the bounded worker (up to the 512 MiB upload
limit). The web proxy admits the whole multipart registration request, including framing and metadata, with a 513 MiB
cap on that route and streams it to the API without buffering it in the web container; every other API route keeps the
512 MiB whole-request cap. FastAPI/Starlette parses multipart uploads before the route runs and spools uploads over
1 MiB into the process temporary directory (`/tmp`, a 600 MiB tmpfs in production), outside that route-level bound.
The registration admission middleware holds one process-local permit before multipart parsing, so each API process
admits at most one registration request at a time; its 513 MiB whole-request cap is bounded against that process's
600 MiB `/tmp` contract. This is a per-process limit only, not a guarantee for multiple API processes, aggregate
capacity, or other temporary files. No new operator-facing setting is required. Queued page-enrichment jobs
submitted from the UI
for one or more selected pages, document ingestion, and single-turn generation run asynchronously through the SQLite
queue and worker.

`POST /api/v1/documents` accepts the file and registration metadata as multipart form fields, including the
required `corpus_id` and `group_id`. Existing clients can still send metadata in the query string. If a field
is present in both places with different values, the API returns 422. `GET /api/v1/documents/formats` returns
`extensions` and the per-file limit `max_file_bytes`. The web app checks that limit before sending the file
and shows upload and server processing progress. After cancelling, refresh the document list to check whether
registration completed on the server.

- **Documents and provenance:** ingest PDF, DOC, DOCX, TXT, Markdown, and HTML/HTM with structure-aware parsing,
  selectable `recursive-boundaries-v3` (newline-first) or `recursive-sentence-first-v2` (sentence-first) chunks
  (earlier `recursive-boundaries-v2`/`recursive-sentence-first-v1` remain accepted for replay), page
  or structure locators, page OCR/visual enrichment, integrity reports, and preserved source declarations. Legacy
  episodes with no declaration keys keep historical compatibility by resolving declarations from the registered
  document; once any declaration key is recorded, `author`, `source_url`, `authorization_note`, and `usage_note` must
  match the registered document exactly. Stored evidence references without declaration fields are accepted only when
  the registered document also has no declarations, and validation never backfills stored metadata.
- **Graph and retrieval:** versioned extraction profiles, strict entity-context resolution, admin-only merge records,
  append-only relation endpoint corrections (`split`/`merge`/`restore`) with revision and raw-evidence SHA-256 guards
  and document dependencies, and bounded hybrid retrieval. Neo4j ordering is deterministic (`score DESC, uuid ASC`).
  Admin-only RRF details and a per-process query-vector cache are available; cache hits re-check sources, reviews,
  corrections, and scopes. Graph retrieval and stored sample/export evidence revalidate each referenced chunk's
  unique identity, ownership, non-empty text, and digest.
- **Single-turn datasets:** versioned scenario templates and immutable snapshots feed single-turn question, optional
  `think`, and answer generation, teacher scoring, human review, DPO preference selection, and approved-only
  Alpaca/ShareGPT/GRPO/DPO exports plus LLaMA-Factory SFT/DPO ZIP packages (`llamafactory.sft.zip.v2`,
  `llamafactory.dpo.zip.v2`). Versioned think-step and answer-style generation templates with reviewer identity,
  publish/enable and deactivate/disable lifecycle, immutable content versions, and pinned job/sample snapshots
  (ID, registry version, content SHA-256, and export metadata) select prompt content for generation; legacy inline
  template requests remain supported, and disabled or newer template versions never alter queued jobs or existing
  samples. Alpaca and LLaMA-Factory SFT keep each sample's instruction and never
  inject a language-specific default: an unset instruction stays empty (the reader accepts that while
  `input` carries the task), and an export request can set one explicit instruction override that is
  recorded in the manifest. LLaMA-Factory packages contain only `data.jsonl` and `dataset_info.json` using the
  documented custom-dataset column mappings; each JSONL record keeps the documented export metadata allowlist in a
  `metadata_json` string column that is not a training field and is absent after official preprocessing.
  The same sample instruction reaches a different role per format: SFT maps it to `instruction` (the
  `prompt` column, rendered as user content by LLaMA-Factory's default SFT template, with no system
  column), ShareGPT uses an optional system message, and DPO/LLaMA-Factory DPO map it to `system`.
  A blank instruction is omitted from ShareGPT and written as a null DPO system, never as an empty
  turn; the current DPO schema rejects blank `system` strings, while historical v3/v4 records
  normalize them to null. LLaMA-Factory v2 also normalizes its `''` no-system column sentinel.
  These are established versioned mappings, not interchangeable field conventions. Stored
  samples and the business API keep their complete metadata; unlisted keys are not exported, and an omit-think
  export also drops the free-form think template snapshot. New scenario-field evidence is written as
  `snapshot-fields.v2` with excerpts bounded to 2,000 characters and a truncation mark, the root value
  identified by `#` (an empty-key child stays `/`), and deep or over-long scenario paths collapsed to one
  reference at the deepest exact path. Historical `snapshot-fields.v1` and unmarked samples keep their
  original exact, unbounded references and remain readable and exportable. Project readers still
  accept legacy `data.json` packages. In an isolated offline container with synthetic fixtures, LLaMA-Factory 0.9.5
  officially read and tokenized all four v2 cases (SFT/DPO with think on/off) through `get_dataset_list`,
  `_get_merged_dataset`, and `get_dataset`; v1 `data.json` with heterogeneous same-key metadata failed official
  Arrow conversion. Formal training scale, model weights/training, and real approved samples remain unaccepted; the
  development image does not install LLaMA-Factory. Reproduce with `tests/business_core/test_llamafactory_int.py` in
  a one-off `graphiti-app-dev:latest` container (`network_mode: none`, `--pull never`) that read-only mounts an
  external LLaMA-Factory 0.9.5 venv at `/opt/lf-venv` and appends `/opt/venv` site-packages for pytest. The test
  asserts the canonical readback, official aligned records and tokenized training fields for all four cases.
  Built-in LLaMA-Factory SFT/DPO readers and writers share
  format-specific bounds: ZIP input at most 128 MiB, `dataset_info.json` at most 1 MiB, `data.jsonl`/`data.json` at
  most 64 MiB, and combined declared member sizes at most 65 MiB. Readers accept only `ZIP_STORED` and `ZIP_DEFLATED`
  members (the writers emit `ZIP_DEFLATED`) and check declared sizes and compression methods before decompressing
  member content, then stream each member in 64 KiB chunks with CRC-32 validation. These member-read bounds apply
  after `ZipFile` parses the ZIP container metadata, which itself is capped by the 128 MiB input bound. Writers
  reject oversize packages before returning bytes. No compression-ratio threshold is applied, so valid repetitive
  exports remain readable.
  To get a separate trainer-only copy without the unmapped `metadata_json` column, either opt in on the
  dataset export page/API (`trainer_only: true` on a LLaMA-Factory SFT or DPO export request) or run
  `docker compose -f docker-compose.dev.yml run --rm app-dev uv run python scripts/project_llamafactory_trainer.py /workspace/export/canonical-sft.zip --format llamafactory_sft --output /workspace/export/trainer-only-sft.zip`
  (or `--format llamafactory_dpo`). The API option is explicit and defaults to off: the server always
  builds, validates, and retains the canonical metadata-rich package in export history, and the response
  carries the derived copy with its own `llamafactory.trainer-only.zip.v1` label and source hash headers;
  the manifest records both hashes. The script output path must be new: the copy is staged in a sibling temporary
  file and published atomically without replacing an existing file, hardlink, or symlink, and a failure
  leaves no partial output. Unpack it and point LLaMA-Factory at the extracted directory, for example
  `dataset_dir: /workspace/export/trainer-only-sft` with `dataset: graphiti_sft` (or `graphiti_dpo`) in the
  training config; `dataset_info.json` keeps its column mapping. Removing `metadata_json` does not redact
  training text, and the canonical ZIP stays authoritative because the project readers still require
  `metadata_json`.
  Exports revalidate schema, approval, evidence, reviews,
  dependencies, and source policy; archive downloads check manifest visibility, disabled sources, revocation,
  expiry, and file SHA-256 without re-running sample validation. When generation produces no supported samples, the
  `dataset_generation` job still ends
  `succeeded` with a diagnostic result (`status=failed`, `sample_ids=[]`, and stop reason
  `no_verified_graph_evidence`, `no_usable_questions`, or `no_supported_samples`); the task is marked failed, no
  samples are stored or sent to review, and configured-goal coverage is retained without candidate fact labels while
  the UI shows the mapped reason and metrics.

### Chunking and document integrity

- **Chunk strategies and defaults:** the default `recursive-boundaries-v3` is newline-first (paragraph → line break →
  sentence); `recursive-sentence-first-v2` is sentence-first (paragraph → sentence → line break) for text with soft line
  breaks. The earlier `recursive-boundaries-v2` and `recursive-sentence-first-v1` identifiers keep their historical
  top-level-only section prefixes so existing records replay unchanged, while the current versions render the deepest
  fitting section-path suffix. The selected strategy version is stored on the document, chunks, graph episodes, and evidence. The UI upload
  form defaults to minimum/maximum/overlap `800/4000/400`, while the API defaults to `0/4000/400` (validation requires
  `min + overlap < max`). The document page loads the stored values and strategy. Use
  `POST /api/v1/documents/{document_id}/chunk-preview` before graph ingestion starts to preview a proposed profile, then
  `PUT /api/v1/documents/{document_id}/chunk-profile` to apply it; parameter, strategy, or source changes and ingestion
  start invalidate previews.
- **Overlap budget and boundary alignment:** the effective profile overlap target is capped at
  `(chunk_max_characters - 1) // 3`, so a full core keeps at least twice as many new characters as repeated ones; section
  prefixes, synthetic table headers, and short source fragments may reduce a chunk's measured
  `overlap_characters` further. Chunk diagnostics and previews keep the configured `overlap_characters` target alongside
  `effective_overlap_characters`, and the UI labels configured target, effective cap, measured range, and impact
  separately. Saved profiles keep their configured values and remain readable and replayable. A saved result that
  predates `effective_overlap_characters` does not get a newly derived cap: the UI shows only a recorded value, while a
  fresh preview, report, or explicitly marked re-cut prediction may show the current rule's cap. Source splitting and
  overlap truncation use the Unicode extended-grapheme-cluster rules (UAX #29) from the `regex` package, declared as a
  direct dependency with the locked `>=2025.11.3,<2026` range (currently resolved to 2025.11.3), and prefer legal word
  boundaries before clusters; when one word or cluster cannot fit the hard maximum, a deterministic code-point
  fallback still preserves bounded non-empty chunks, exact source locators, and hashes.
- **Ingestion snapshot and resubmission:** queueing `POST /api/v1/documents/{document_id}/ingest` pins
  `source_snapshot_sha256` (plus the embedding and extraction profiles). While the document remains `not_started`
  (queued but not yet claimed), changing a chunk profile or enriching pages is still allowed, but it invalidates that
  queued snapshot: resubmit a new ingestion job, because the old job is rejected instead of rewriting the current
  document. Legacy queued payloads that omit `source_snapshot_sha256` keep unpinned behavior; a present null, empty, or
  malformed digest fails rather than being treated as legacy.
- **Document responses and integrity:** `GET /api/v1/documents/{document_id}` and
  `PUT /api/v1/documents/{document_id}/chunk-profile` return the public `DocumentResponse` without internal
  `storage_key` or `ingest_lease_token`. Document detail validates stored page and source-block identities and every
  chunk's identity, scope, non-empty text, source attribution, and `text_sha256`; chunk lookup validates only the
  requested matching chunks. Neither reads the stored original file. Page images and single/batch OCR enrichment read the stored original
  PDF only when needed and verify it against the registered SHA-256: on the HTTP path a missing original returns 410 and
  a digest mismatch returns 409, while a worker batch enrichment job reports failure instead of HTTP 410/409.
  Unauthorized scope/role access returns 403, missing documents/chunks/pages return 404, invalid request parameters
  return 422, and stored-integrity or stale-profile/preview conflicts return 409 without exposing source text or
  mutating stored data. Page images use `Cache-Control: private, no-store`.
- **Compatibility and OCR updates:** requests that omit `chunking_strategy_version` keep a current supported stored
  value, while legacy `unversioned-legacy` resolves to the default; explicit null or unsupported versions return 422.
  Single-page and batch OCR/page enrichment rebuild chunks inside the same transaction (a batch rebuilds once) and
  preserve the stored supported strategy, migrating legacy records to the default.
- **Ingestion cancellation and failure reconciliation:** cancellation and terminal failure reconcile the job queue
  and document metadata in separate SQLite transactions via `domain_reconciled=0` and worker retries, not one global
  transaction. Queued/retry-wait cancellation cancels immediately and marks a source-matching unclaimed `not_started`
  document failed (a first cancellation may also replace an earlier `failed` state); running cancellation records a
  request that the worker enforces at checkpoints. A `processing` document is released only when still owned by the
  same job ID (including after same-job lease replacement); later jobs, completed documents, repeated/terminal
  reconciliations of failed documents, changed source snapshots, and out-of-scope documents are preserved. If a
  `document_ingest` job ends `failed` (including final-attempt lease expiry), worker reconciliation releases only the
  matching `processing` document still owned by that job, marks it `failed`, preserves stored pages, source blocks, and
  chunks, allows a new ingestion submission, and does not auto-retry. Malformed stored terminal rows (for example,
  invalid payload JSON, job identifiers, timestamps, or model fields, including SQLite's permitted NULL
  `TEXT PRIMARY KEY` values) are isolated per row during reconciliation. Raw pagination uses NULL-normalized sort keys
  plus the SQLite rowid as a stable total-order tie-break, preserving `updated_at`/`job_id` chronology for valid jobs
  without letting malformed rows make the cursor skip healthy jobs at the same timestamp. The worker emits only a
  rate-limited sanitized summary of skipped-row count, error classes, and rowid span (never payloads, job identifiers,
  or credentials), leaves
  `domain_reconciled=0` for operator repair instead of marking the row reconciled, and continues scanning past batch
  limits so healthy terminal jobs still progress. This isolation does not repair stored rows; malformed queued or
  running rows and malformed jobs read through the API still follow the normal strict claim, dispatch, and validation
  paths.

## Roles and API

Login uses username/password with scrypt-hashed passwords and returns a bearer `access_token` (`token_type: bearer`)
and `expires_at`. The server stores only a SHA-256 digest of session tokens; sessions expire and can be revoked. Access
is enforced server-side with assigned corpus and graph scopes; `system_admin` manages users. Credential values and
secrets must not be placed in documentation, source files, settings/job snapshots, export manifests, or logs.

Roles are `data_admin`, `data_preparer`, `reviewer`, `read_only`, and `system_admin`:

- `data_admin` and `system_admin` access all scopes and administer extraction profiles, relation corrections, export
  policies, and revocation.
- `data_admin`, `data_preparer`, and `system_admin` handle ingestion, scenarios, generation, teacher scoring, export
  preview/export, and archive downloads.
- `reviewer`, `data_admin`, and `system_admin` review samples and relation evidence. Sample reads are available to all
  roles; `read_only` sees approved samples only within visible scopes (other status filters return empty and unapproved
  details return 404).
- Export listing is visible to all roles within visible scopes; archive download is restricted as above.

All business routes are under `/api/v1` and require a bearer session except `POST /api/v1/auth/login`.
`GET /healthcheck` is unauthenticated process liveness; `GET /readyz` is unauthenticated bounded readiness for SQLite
and the configured graph backend (Neo4j, or FalkorDB when `DB_BACKEND=falkordb`) with a very short dependency-result
cache to coalesce concurrent probes (the worker additionally requires fresh worker-loop heartbeats and exposes the same
readiness check on its loopback health port); `GET /api/v1/health` checks business database readiness and requires a
bearer session.

- **Auth/users:** `POST /auth/login`, `POST /auth/logout`, `GET/POST /users`, `PATCH /users/{user_id}`.
- **Documents/diagnostics:** `POST/GET /documents`, `GET /documents/{document_id}`, `GET /documents/formats`, chunk
  lookup/preview/profile endpoints, page image and enrichment endpoints and page-enrichment jobs,
  `POST /documents/{document_id}/ingest`, and `GET/PUT /documents/{document_id}/export-policy`.
- **Scenarios/tasks/jobs:** `/scenarios/templates` create/list/get, version create/diff, submit/review/publish/
  deactivate, instantiate; `/scenarios/instances` snapshot creation/read and instantiation reads; `/tasks` create/
  list/get; `/jobs`, `/jobs/{job_id}`, `/jobs/{job_id}/events`, and `POST /jobs/{job_id}/cancel`.
  The worker and job-cancellation reconciliation manage task `status`, `progress`, and `error`.
  `PATCH /tasks/{task_id}` returns 405. To cancel queued or running generation, call
  `POST /jobs/{job_id}/cancel`. To retry failed or cancelled generation, create a new task and submit
  `POST /tasks/{task_id}/generate` for that task. Existing tasks remain readable through the list/get endpoints.
- **Graph:** `GET/POST /graph/extraction-profile`, `GET /graph/search`, `GET /graph/episodes/{episode_uuid}/resolution`,
  `GET/PUT /graph/relations/{edge_uuid}/corrections`, and `PUT /graph/relations/{edge_uuid}/review`.
- **Generation templates and generation/review/export:** `/generation/templates` create/list/get, version create/diff,
  submit/review/publish/enable/deactivate/disable for versioned think-step and answer-style templates;
  `POST /tasks/{task_id}/generate`, `/samples` list/get, score, and review,
  `POST /datasets/export/preview`, `POST /datasets/export`, `GET /datasets/exports`,
  `GET /datasets/exports/{export_id}/download`, and `POST /datasets/exports/{export_id}/revoke`.

Module boundaries, current dependency exceptions, and the `/api/v1/jobs` v1 contract are documented in
[spec/business_module_contracts.md](spec/business_module_contracts.md). Frontend workflow and interaction details
are in [frontend/README.md](frontend/README.md).

## Develop and test in containers

Use `app-dev` for Python checks/tests and `web-dev` for frontend checks. Do not run project Python services or tests
with host Python/`uv`, and do not test against development or production Compose projects, volumes, or databases. The
test override (`docker-compose.test.yml`) resets `env_file` and ports and uses project-scoped test volumes, so real
`.llm_config` is not injected as container environment variables. It still bind-mounts the whole repository at
`.:/workspace`, so `.llm_config`, `.env*`, local PDFs, and databases inside the repository remain visible to
containers; that mount is **not a secrecy boundary**. Tests must not read, print, or depend on real configs or
credentials, and no credential belongs in shell history, source files, or fixtures.

Run this isolated script from the repository root. The subshell scopes the `EXIT` trap and cleanup removes only this
unique project's containers, network, and test volumes; cleanup failures propagate. It builds only `app-dev`, starts
only project-scoped Neo4j with `--wait`, checks the lockfile, runs lint and tests in `app-dev`, and runs `npm ci`,
`npm test`, and `npm run build` in `web-dev` with anonymous volumes for `node_modules` and `dist` so a running
development frontend is not overwritten.

```sh
(
  set -eu
  TEST_PROJECT="graphiti-test-$(date +%s)-$$"
  case "$TEST_PROJECT" in graphiti-test-*) ;; *) echo "unexpected project name" >&2; exit 1;; esac
  compose() { docker compose -p "$TEST_PROJECT" -f docker-compose.dev.yml -f docker-compose.test.yml --profile integration "$@"; }
  cleanup() {
    rc=$?
    compose down --volumes --remove-orphans || rc=$?
    exit "$rc"
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  compose build app-dev
  compose up -d --wait neo4j
  compose run --rm -T --no-deps app-dev sh -ec 'cd /workspace && uv lock --check'
  compose run --rm -T --no-deps app-dev make lint
  compose run --rm -T --no-deps app-dev make test
  compose run --rm -T --no-deps \
    -v /workspace/frontend/node_modules -v /workspace/frontend/dist \
    web-dev sh -ec 'npm ci && npm test && npm run build'
)
```

`make lint` runs Ruff and Pyright. `make test` runs core tests with `/opt/venv`, server tests under `/workspace/server`
with `/opt/server-venv`, and PyArrow dataset tests with `/opt/server-venv`; it also runs the real PDF corpus tests when
local PDFs are present. To rerun a single module, replace the `make test` line in the same subshell before cleanup, for
example:

```sh
compose run --rm -T --no-deps app-dev sh -lc \
  'cd /workspace/server && PYTHONPATH=/workspace:/workspace/server /opt/server-venv/bin/python -m pytest tests/test_business_traceability.py -q'
```

For core tests, run `/opt/venv/bin/python -m pytest tests/... -q` from `/workspace` with `PYTHONPATH=/workspace`; for
PyArrow dataset tests, use `/opt/server-venv`. Live reference server/MCP `integration` suites self-skip without
`OPENAI_API_KEY`, which is not an end-to-end pass.

Real-data core tests read local PDFs from the gitignored `spec/舰队战术合集/` directory; obtain the public source books
legitimately, place them there, and verify SHA-256 prefixes against
[spec/document_graph_validation.md](spec/document_graph_validation.md). Do not commit PDFs, OCR/visual output,
extracted or generated datasets, business databases, `.llm_config`, deployment env files, or credentials.

## Deploy the business application

Create a deployment env file outside the repository from `.env.business.example`. If the target file already exists,
leave it untouched and edit it in place — it may contain real deployment credentials. Keep it secret and never commit
it.

```sh
set -eu
BUSINESS_ENV="$HOME/.config/graphiti/.env.business"
mkdir -p "$(dirname "$BUSINESS_ENV")"
if [ ! -e "$BUSINESS_ENV" ]; then
  cp .env.business.example "$BUSINESS_ENV"
  chmod 600 "$BUSINESS_ENV"
fi
```

Edit `$BUSINESS_ENV` with deployment values before starting the services, including LLM and Neo4j credentials and the
initial administrator account. Record the actual release or source revision in `BUSINESS_CODE_VERSION` or in
`VCS_REF` when building the shared backend image.

The tracked example is intentionally incomplete: `LLM_API_KEY`, `LLM_MODEL_ID`, `NEO4J_PASSWORD`,
`BUSINESS_AUTH_BOOTSTRAP_USERNAME`, and `BUSINESS_AUTH_BOOTSTRAP_PASSWORD` are empty, so a freshly copied,
unedited file cannot start the business stack. Compose refuses to render while `LLM_API_KEY` or
`NEO4J_PASSWORD` is empty, and the API refuses to start on an empty user database until an administrator
exists. For the first start, set `LLM_API_KEY` to a real provider key, `NEO4J_PASSWORD` to a unique secret,
and set both bootstrap values together to a unique administrator username and password. Once the
administrator exists, empty both bootstrap values again; existing user databases ignore them and restart
without them. Published template placeholders (`replace-with-...`) are rejected: a placeholder database
password aborts startup, and placeholder provider credentials keep `/readyz` unavailable. An older copy of
the template that still contains the published example bootstrap password is rejected at first start with a
fixed message and creates no account. Existing deployment env files and databases are preserved as they
are: this template change never rotates secrets or migrates stored users.

### Environment values, quoting, and optional settings

Compose reads `$BUSINESS_ENV` through `--env-file` with its dotenv parser, not as a shell script. In unquoted or
double-quoted dotenv values, Compose expands `$NAME`/`${NAME}` (an unset name warns and becomes empty), treats a `#`
preceded by whitespace as a comment in unquoted values, strips leading/trailing whitespace from unquoted values, and
otherwise preserves internal spaces. A literal `$` in unquoted or double-quoted values must be written `$$` (or `\$`
inside double quotes); double quotes also interpret backslash escapes. Wrap values containing `$`, `#`, spaces, or
quotes in single quotes instead:

```dotenv
LLM_API_KEY='provider$value # with spaces'
NEO4J_PASSWORD='pa$word # with spaces'
```

Inside single quotes every character is literal, including `$`, `#`, spaces, and double quotes. Do not also double `$`
to `$$` inside single quotes: that would put two literal dollar signs in the value. If a value contains a single quote,
use double quotes with escapes, for example
`BUSINESS_AUTH_BOOTSTRAP_PASSWORD="it's a \$ecret # 1"` (escape `\` as `\\` and `"` as `\"`). Do not `source` dotenv
files as shell scripts; the same dotenv quoting rules apply to the development root `.env` and `.llm_config`. Shell
environment variables override `--env-file` values, and Compose substitutes those values without dotenv re-parsing;
quote them with shell rules instead (`export NEO4J_PASSWORD='pa$word # with spaces'`). In a shell, double quotes still
expand `$` and `$$` is the process ID, so do not copy `$$` escaping into shell assignments.

The env file configures only values explicitly forwarded by `docker-compose.business.yml`. `LLM_API_KEY` and
`NEO4J_PASSWORD` are required (Compose refuses to render the config when either is missing). On an empty database,
`BUSINESS_AUTH_BOOTSTRAP_USERNAME` and `BUSINESS_AUTH_BOOTSTRAP_PASSWORD` must be set together for first startup and
can be emptied after the first administrator exists; the tracked example leaves both empty. Setting only one of them
fails startup, and published `replace-with-...` placeholder passwords are rejected even when a username is
supplied. Formal export uses
`BUSINESS_CODE_VERSION`, falling back to the image's `VCS_REF` when the variable is unset or empty. If the resolved version is blank or `unknown`, startup and preview
remain available. The remaining settings are optional because Compose supplies defaults or the application derives
persistent defaults:

- `BUSINESS_WORKER_CONCURRENCY` (1–16, default 4) and `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY` (1–4, default 2) apply
  to `business-worker` jobs and batch page enrichment. Each job attempt also has monotonic total/no-progress
  deadlines (generation 1 h/5 min, document ingestion 4 h/15 min, page enrichment 2 h/15 min). The watchdog
  follows the current attempt's stage, percentage and completed work count. Lease renewal does not reset the idle
  deadline. A timed-out attempt is cancelled first. A drained attempt can retry within its retry budget, and an
  undrained attempt fails terminally. Native threads (PDF rendering, synchronous SDK calls) cannot be force-killed.
  The job lease fences business writes. Both normal and retained undrained attempts count toward
  `BUSINESS_WORKER_CONCURRENCY`, and new claims pause while that capacity is occupied.
- `BUSINESS_GRAPH_INGESTION_WINDOW` (1–64, default 4) bounds concurrent ingestion units per graph in each API/worker
  process.
- `BUSINESS_GRAPH_INGESTION_STATE_PATH` left empty derives `/data/business.db.graphiti-ingestion.sqlite3` next to
  `/data/business.db` on the persistent `business_data` volume; if set, it must be a persistent SQLite path separate
  from `/data/business.db`.
- `BUSINESS_SCENARIO_REVIEW_SEPARATION` (default `false`) enables four-eyes scenario template review in
  `business-api`: the account that submitted a version cannot approve or reject it. Other authorized reviewers keep
  the existing state machine, and publish, deactivate, copy, and task snapshot behavior is unchanged.
- `GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT` is forwarded to both `business-api` and `business-worker` and caps the
  Neo4j fulltext index hits per query. Empty (the default) keeps exact post-filter recall and ordering; a positive
  integer (1–2,147,483,646) bounds hot-term queries at the cost of possibly hiding valid filtered results. Keep it at
  least twice the largest search limit you serve. See `docs/neo4j-fulltext-candidate-limit.md`.
- `BUSINESS_NEO4J_HEAP_SIZE` (default `2G`), `BUSINESS_NEO4J_PAGE_CACHE_SIZE` (default `512M`),
  `BUSINESS_NEO4J_GC_LOG_MAX_SIZE` (default `20M`), and `BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER` (default `5`) configure
  the Neo4j JVM inside its 4G container limit and its GC log rotation. The memory defaults follow
  `neo4j-admin server memory-recommendation --memory=4g`. Keep heap + page cache at or below 3G, and recreate the
  Neo4j service after changing them. `/logs` persists on the separate `neo4j_logs` volume with bounded rotation;
  see `spec/business_deployment.md` for the retention contract.
- `LLM_BASE_URL`, `LLM_MODEL_ID`, `EMBEDDING_MODEL_ID`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_DIM`
  (default 4096), and `GRAPHITI_EMBEDDING_MODEL` select model endpoints and models. When `EMBEDDING_MODEL_ID` is empty,
  the cached local FastEmbed model is used; setting an external embedding model requires both `EMBEDDING_API_KEY` and
  `EMBEDDING_BASE_URL`.
- `BUSINESS_WEB_BIND` (default `0.0.0.0` when unset) and `BUSINESS_WEB_PORT` (default 8080) select the host interface
  and port mapped to the web container's 8080 listener. `.env.business.example` sets `127.0.0.1` for loopback-only
  access; pair that with a same-host TLS reverse proxy, and use `0.0.0.0` or a specific interface only for authorized
  networks behind a host firewall. `NEO4J_USER` defaults to `neo4j`. `VCS_REF` is optional image build metadata and
  fallback.
- `BUSINESS_TRUSTED_PROXIES_FILE` optionally points the web container's read-only
  `/etc/nginx/snippets/trusted-proxies.conf` mount at a deployment-owned snippet. It must be an absolute path to an
  existing readable regular file; Compose resolves relative paths against the Compose project directory and refuses
  to create a missing host path. Leave it unset to trust no forwarded header; the tracked default is inert. Only list
  the actual outer TLS proxy address/CIDR in that file. Before `up`, pass the configured path explicitly to
  `bash scripts/check_business_trusted_proxies.sh /etc/graphiti/trusted-proxies.conf`; Compose env files are not
  automatically loaded by the shell script.

Compose fixes the `/data` database/document paths, `GRAPHITI_TELEMETRY_ENABLED=false`, and
`BUSINESS_TRUST_PROXY_HEADERS=true` (only the frontend's single resolved `X-Real-IP`, not arbitrary client
forwarding headers); settings not forwarded by `docker-compose.business.yml`, such as the server's session TTL,
keep their built-in defaults.

New deployments use the explicit isolated project `-p graphiti-business` and this protected env file outside the
repository. Business deployments must not share a project name with the development (`graphiti`) or reference stack.
Existing deployments upgrading in place must keep their existing project name and volumes; do not blindly switch
project names, recreate containers, or delete volumes. If an existing deployment still shares a name with the
development or reference stack, back it up and plan an isolated migration instead of renaming or deleting volumes.

```sh
set -eu
docker compose -p graphiti-business --env-file "$HOME/.config/graphiti/.env.business" \
  -f docker-compose.business.yml up --build -d
```

Production `business-api` and `business-worker` share the `graphiti-business-backend:local` image reference and the
same explicit build contract (repository root context, `server/Dockerfile.business`, and the same `VCS_REF` build
argument). Compose passes `VCS_REF` from the deployment env file only as a build argument; the Dockerfile bakes it
into the image's built-in `VCS_REF` environment fallback and its `org.opencontainers.image.revision` label. That
label reflects the supplied revision string and is not a verified attestation of the built source. At runtime a
nonempty `BUSINESS_CODE_VERSION` takes precedence; only when it is unset or empty does the app fall back to the
image's `VCS_REF`. Missing, empty, or `unknown` values still reject formal export with HTTP 422 while preview
reports a warning.

Changing `VCS_REF` is a build-time change: rebuild the shared backend image and recreate both `business-api` and
`business-worker` together. Building alone does not replace running containers, and rebuilding or recreating only
one service can leave API and worker on different revisions. The `up --build -d` command above rebuilds the shared
image and recreates both services. Changing only runtime settings such as `BUSINESS_CODE_VERSION` does not require
a rebuild, but recreate both services together so they load the same value.

The web port is published on `0.0.0.0:8080` by default when `BUSINESS_WEB_BIND` is unset (`BUSINESS_WEB_PORT`
changes the host port; `.env.business.example` sets `BUSINESS_WEB_BIND=127.0.0.1` for local-only access). For
loopback-only deployments, run a TLS-terminating reverse proxy on the same host and forward to `127.0.0.1:8080`;
do not expose the plaintext HTTP port to other hosts. The web, API, and worker services run
non-root with read-only root filesystems and declared writable storage/tmpfs; the shared backend image gives API and
worker the same fixed `10001:10001` identity, and production Compose bounds each service's pids and Docker log
retention. Neo4j is not included in the read-only root scope. Neo4j data and operational logs use separate named
volumes (`neo4j_data` and `neo4j_logs`); the log volume is bounded by Neo4j's log configuration and is not part of the
business backup set. Existing `business_data` volumes, restored backups, and
bind mounts must be checked and repaired offline when their owner differs; never add recursive chown to startup. Web,
API, worker, and Neo4j run as separate containers with health checks and persistent volumes; API publishes no host
port, and Neo4j is only on the internal `graph` network. Put the web service behind a TLS-terminating proxy and
restrict network access at the host firewall. Real client addresses behind that proxy are opt-in: by default nginx
trusts no forwarded header and all proxied clients share one login rate-limit address. Set
`BUSINESS_TRUSTED_PROXIES_FILE` to a snippet that lists only the actual outer proxy address/CIDR; the trust boundary,
Docker NAT caveat, and the unconfigured degradation are documented in [spec/business_deployment.md](spec/business_deployment.md).

Shutdown is explicit and bounded: `stop_grace_period` is 120s for the API, worker, and Neo4j and 30s for web, so
in-flight requests, running jobs, and database shutdown get more than Docker's 10s default without letting a stop
hang. The worker stops claiming new jobs on SIGTERM and leaves unfinished jobs to lease recovery. Values and
rationale are documented in [spec/business_deployment.md](spec/business_deployment.md).

## Limits and validation status

Full first-phase acceptance is not complete. Open sign-off items and technical decisions are in
[spec/business_decisions.md](spec/business_decisions.md), remaining work in
[spec/business_implementation_todo.md](spec/business_implementation_todo.md), validation boundaries, measurements, and
report paths in [spec/document_graph_validation.md](spec/document_graph_validation.md), and the annotation contract in
[spec/graph_gold_set_format.md](spec/graph_gold_set_format.md). Recorded checks are small diagnostics, not full-corpus
or accuracy acceptance, and none supplies human approval, verified gold labels, or fact-level precision/recall.
Multi-turn Q&A generation and aggregate dataset quality evaluation are future-phase work, not first-phase acceptance
failures.

- **Parsing and enrichment:** DOC conversion depends on `antiword`; DOCX extracts body text plus canonical
  `word/headerN.xml`, `word/footerN.xml`, `word/footnotes.xml`, `word/endnotes.xml` and `word/comments.xml`
  paragraph/table text with explicit `part_path`/`part_role` metadata (images, drawing/shape modeling, tracked
  changes, equations, block-level content controls, non-canonical or external targets, embedded `altChunk` content
  (rejected explicitly), and section-to-page header/footer mapping remain unsupported);
  complex PDF layouts remain partial; real-file DOC/DOCX/HTML and chunk-boundary acceptance are incomplete. The offline
  comparison of the two chunk strategies measures structural boundaries, lengths, and coverage only, not semantic
  quality or strategy preference. Full-corpus OCR/visual enrichment and graph ingestion are not complete; many scanned
  pages still need visual enrichment.
- **Extraction and review:** extraction profiles pin version/hash before queueing; legacy scopes with graph data but no
  recorded profile use the default profile and cannot adopt a custom one. Endpoint mappings are guidance, not a
  guarantee that every extracted relation conforms. Manual review is required for OCR/visual quality, relation facts,
  citation boundaries, evidence entailment, entity disambiguation, and source/export approvals; locators, OCR text,
  teacher scores, or support flags do not prove correctness.
- **Storage and scale:** SQLite, local volumes, and the single-node worker are evaluation storage, not high availability
  or production backup/recovery. Exports are SQLite BLOB archives with seven-day expiry; `business-api` is the single
  scheduled maintenance owner and periodically runs export cleanup plus the bounded verified retention sweep
  (`BUSINESS_RETENTION_SWEEP_INTERVAL_SECONDS`, session/job-event/terminal-job/export-manifest windows, failed sweeps
  logged and retried). Active/in-flight/unreconciled jobs and retained idempotency/replay semantics are preserved;
  terminal jobs are archived before deletion and restore is available through the retention CLI. Audit rows stay
  append-only and are never deleted or rotated by the automatic sweep; `python -m graph_service.business.audit_integrity`
  (or `retention verify-audit|export-audit|checkpoint-audit|verify-audit-export`) verifies hashes and append-only
  triggers, exports self-contained audit files, and checks external checkpoints for truncation or chain rewrites.
  Archive files, external checkpoint storage/anchoring, audit rotation, and disk alerts remain operator
  responsibilities. Archive downloads recheck manifest visibility, disabled sources, revocation,
  expiry, and file SHA-256 without re-running sample validation. Coverage diagnostics are not exhaustive;
  target-framework reader round trips, large-scale queues/storage, and backup/recovery remain incomplete.
- **Frontend and remaining scope:** the frontend uses pinned OpenUI components in standard React pages, including
  generation; the OpenUI Lang `Renderer` is not mounted or required (the API returns no OpenUI Lang messages). Job
  tracking stays in session memory: after identity confirmation it fetches the latest up to 100 authorized server jobs;
  new jobs tracked during the current login do not push known `queued`/`running`/`retry_wait` jobs out of the retained
  list, terminal jobs beyond that window are pruned, and refresh does not guarantee restoring jobs outside the API
  window or local temporary context. The legacy `graphitiBusinessJobs` local cache is removed. Recorded browser checks
  cover the document list at 1440/390/320/760 and isolated queue/cancel/requeue flows, not full-site or cross-device
  acceptance. Multi-turn generation, deletion/retention workflows, and explicit graph replacement/retirement are not
  implemented.

---

## Upstream Graphiti Framework

Graphiti is an upstream open-source framework developed by [Zep](https://www.getzep.com) and contributors at
[getzep/graphiti](https://github.com/getzep/graphiti). Use the upstream
[repository](https://github.com/getzep/graphiti), [documentation](https://help.getzep.com/graphiti), and
[paper](https://arxiv.org/abs/2501.13956) for framework-level guidance. The framework material below is retained for
reference and is separate from the authenticated B/S application; the root `docker-compose.yml` and reference
REST/MCP servers below are not part of its runtime topology.

&nbsp;

<p align="center">
    <img src="images/graphiti-graph-intro.gif" alt="Graphiti temporal walkthrough" width="700px">
</p>

&nbsp;

## What is a Context Graph?

A **context graph** is a temporal graph of entities, relationships, and facts — like *"Kendra loves Adidas shoes (as of
March 2026)."* Unlike traditional knowledge graphs, each fact in a context graph has a validity window: when it became
true, and when (if ever) it was superseded. Entities evolve over time with updated summaries. Everything traces back to
**episodes** — the raw data that produced it.

What makes Graphiti unique is its ability to autonomously build context graphs from unstructured and structured data,
handling changing relationships while preserving full temporal history.

A context graph contains:

| Component | What it stores |
|-----------|---------------|
| **Entities** (nodes) | People, products, policies, concepts — with summaries that evolve over time |
| **Facts / Relationships** (edges) | Triplets (Entity → Relationship → Entity) with temporal validity windows |
| **Episodes** (provenance) | Raw data as ingested — the ground truth stream. Every derived fact traces back here |
| **Custom Types** (ontology) | Developer-defined entity and edge types via Pydantic models |

## Graphiti and Zep

Graphiti is an open-source Python framework for building and querying temporal context graphs. You supply the graph
database, LLM, and embedder, and you build the service around it: ingestion, tenancy, access control, and operations.

[Zep](https://www.getzep.com) is the unified context layer for enterprises. Zep brings data from across a business into
governed context graphs and serves that context to agents in production. Graphiti is the graph construction framework
inside Zep. [Konig](https://www.getzep.com/platform/context-graph-engine/), Zep's graph database service, stores and
serves millions of context graphs with low-latency retrieval.

Teams use both to give agents memory. Neither is an agent memory product: Graphiti is a framework for building graphs,
and Zep unifies, governs, and serves an enterprise's context.

Read our paper: [Zep: A Temporal Knowledge Graph Architecture](https://arxiv.org/abs/2501.13956).

<p align="center">
    <a href="https://arxiv.org/abs/2501.13956"><img src="images/arxiv-screenshot.png" alt="Zep: A Temporal Knowledge Graph Architecture" width="700px"></a>
</p>

## Zep vs Graphiti

| Aspect | Zep | Graphiti |
|--------|-----|---------|
| **What it is** | The unified context layer for enterprises | An open-source framework for building temporal context graphs |
| **Scope** | Unifies data from across an enterprise into governed context and serves it to agents | Builds and queries graphs inside your own application |
| **Context graphs** | Manages millions of context graphs with governance | Builds and queries the graphs you define |
| **Graph database** | [Konig](https://www.getzep.com/platform/context-graph-engine/), Zep's graph database service, built for millions of context graphs with low-latency retrieval; no third-party graph database required | Bring your own: Neo4j, FalkorDB, Amazon Neptune, or Relate |
| **Users, threads, and ingestion** | Built-in users, threads, and ingestion for messages and business data | Build your own |
| **Retrieval & performance** | Pre-configured, production-ready retrieval with sub-200ms performance at scale | Custom implementation required; performance depends on your setup |
| **Developer tools** | Dashboard with graph visualization, debug logs, API logs; CLI; SDKs for Python, TypeScript, and Go | Build your own tools |
| **Enterprise features** | SLAs, support, security guarantees | Self-managed |
| **Deployment** | Fully managed or in your cloud (BYOC) | Self-hosted only |

### When to choose which

**Choose Zep** if you want an enterprise's context unified, governed, and served to agents in production, without
building and operating that system yourself.

**Choose Graphiti** if you are building temporal context graphs into your own system and will operate the graph
database, retrieval, and surrounding service yourself.

## Why Graphiti?

Traditional RAG approaches often rely on batch processing and static data summarization, making them inefficient for
frequently changing data. Graphiti addresses these challenges by providing:

- **Temporal Fact Management:** Facts have validity windows. When information changes, old facts are
  invalidated — not deleted. Query what's true now, or what was true at any point in time.
- **Episodes & Provenance:** Every entity and relationship traces back to the episodes (raw data) that produced it.
  Full lineage from derived fact to source.
- **Prescribed & Learned Ontology:** Define entity and edge types upfront via Pydantic models (prescribed), or let
  structure emerge from your data (learned). Start simple, evolve as patterns appear.
- **Incremental Graph Construction:** New data integrates immediately without batch recomputation. The graph evolves
  in real-time as episodes are ingested.
- **Hybrid Retrieval:** Combines semantic embeddings, keyword (BM25), and graph traversal for low-latency,
  high-precision queries without reliance on LLM summarization.
- **Scalability:** Efficiently manages large datasets with parallel processing, pluggable graph backends, suitable
  for enterprise workloads.

<p align="center">
    <img src="/images/graphiti-intro-slides-stock-2.gif" alt="Graphiti structured + unstructured demo" width="700px">
</p>

## Graphiti vs. GraphRAG

| Aspect | GraphRAG | Graphiti |
|--------|----------|---------|
| **Primary Use** | Static document summarization | Dynamic, evolving temporal knowledge graphs |
| **Data Handling** | Batch-oriented processing | Continuous, incremental updates |
| **Knowledge Structure** | Entity clusters & community summaries | Temporal context graph — entities, facts with validity windows, episodes, communities |
| **Retrieval Method** | Sequential LLM summarization | Hybrid semantic, keyword, and graph-based search |
| **Adaptability** | Low | High |
| **Temporal Handling** | Basic timestamp tracking | Explicit bi-temporal tracking with automatic fact invalidation |
| **Contradiction Handling** | LLM-driven summarization judgments | Automatic fact invalidation with temporal history preserved |
| **Query Latency** | Seconds to tens of seconds | Typically sub-second latency |
| **Custom Entity Types** | No | Yes, customizable via Pydantic models |
| **Scalability** | Moderate | High, optimized for large datasets |

Graphiti is specifically designed to address the challenges of dynamic and frequently updated datasets, making it
particularly suitable for applications requiring real-time interaction and precise historical queries.

## Installation

Requirements:

- Python 3.11 or higher
- Neo4j 5.26 / FalkorDB 1.1.2 / Amazon Neptune Database Cluster or Neptune Analytics Graph + Amazon OpenSearch / Relate (embedded, Python 3.11+, no server)
  Serverless collection (serves as the full text search backend)
- An API key for an LLM provider: OpenAI, Anthropic, Google Gemini, or an OpenAI-compatible provider

> [!IMPORTANT]
> Graphiti works best with LLM services that support Structured Output (such as OpenAI, Anthropic, and Gemini).
> Using other services may result in incorrect output schemas and ingestion failures. This is particularly
> problematic when using smaller models.

Optional:

- Google Gemini, Anthropic, or Groq API key (for alternative LLM providers)

> [!TIP]
> The simplest way to install Neo4j is via [Neo4j Desktop](https://neo4j.com/download/). It provides a user-friendly
> interface to manage Neo4j instances and databases.
> Alternatively, you can use FalkorDB on-premises via Docker and instantly start with the quickstart example:
> ```
> docker run -p 6379:6379 -p 3000:3000 -it --rm falkordb/falkordb:latest
> ```

```bash
pip install graphiti-core
```

or

```bash
uv add graphiti-core
```

### Installing with FalkorDB Support

If you plan to use FalkorDB as your graph database backend, install with the FalkorDB extra:

```bash
pip install graphiti-core[falkordb]

# or with uv
uv add graphiti-core[falkordb]

# or embedded version (requires Python 3.12+)
pip install graphiti-core[falkordblite]
# or with uv
uv add graphiti-core[falkordblite]
```

### Installing with Amazon Neptune Support

If you plan to use Amazon Neptune as your graph database backend, install with the Amazon Neptune extra:

```bash
pip install graphiti-core[neptune]

# or with uv
uv add graphiti-core[neptune]
```

### Installing with Relate Support

Relate is an embedded graph database that runs inside your Python process, so it needs no
separate server. It requires Python 3.11 or later. Install the Relate extra:

```bash
pip install graphiti-core[relate]

# or with uv
uv add graphiti-core[relate]
```

```python
from graphiti_core import Graphiti
from graphiti_core.driver.relate_driver import RelateDriver

# ':memory:' (the default) is ephemeral; pass a file path to persist the graph
driver = RelateDriver('/path/to/graph.relate')
graphiti = Graphiti(graph_driver=driver)
```

### Optional LLM providers

Use `OpenAIGenericClient` with `base_url="https://api.groq.com/openai/v1"` to use Groq.
The OpenAI-compatible client does not need a Groq extra.

```bash
# Install with Anthropic support
pip install graphiti-core[anthropic]

# Install with Google Gemini support
pip install graphiti-core[google-genai]

# Install with multiple providers
pip install graphiti-core[anthropic,google-genai]

# Install with FalkorDB and LLM providers
pip install graphiti-core[falkordb,anthropic,google-genai]

# Install with Amazon Neptune
pip install graphiti-core[neptune]
```

## Default to Low Concurrency; LLM Provider 429 Rate Limit Errors

Graphiti's ingestion pipelines are designed for high concurrency. By default, concurrency is set low to avoid LLM
Provider 429 Rate Limit Errors. If you find Graphiti slow, please increase concurrency as described below.

Set `max_coroutines` on `Graphiti` to control concurrent operations. The default is `20`. If your LLM provider returns
`429` rate limit errors, set a lower value.

If your LLM provider allows higher throughput, set a higher `max_coroutines` value.

## Quick Start

> [!IMPORTANT]
> Graphiti defaults to using OpenAI for LLM inference and embedding. Ensure that an `OPENAI_API_KEY` is set in your
> environment.
> Support for Anthropic and Gemini is available, too. Other LLM providers — including Groq, DeepSeek, Together,
> OpenRouter, and local servers such as Ollama, vLLM, llama.cpp, and LM Studio — may be used via their
> OpenAI-compatible endpoints; see
> [Using Graphiti with OpenAI-compatible providers and local LLMs](#using-graphiti-with-openai-compatible-providers-and-local-llms).

For a complete working example, see the [Quickstart Example](examples/quickstart/README.md) in the examples directory.
The quickstart demonstrates:

1. Connecting to a Neo4j, Amazon Neptune, or FalkorDB database
2. Initializing Graphiti indices and constraints
3. Adding episodes to the graph (both text and structured JSON)
4. Searching for relationships (edges) using hybrid search
5. Reranking search results using graph distance
6. Searching for nodes with the simplified search interface

The example is fully documented with clear explanations of each functionality and includes a comprehensive README with
setup instructions and next steps.

### Running with Docker Compose

You can use Docker Compose to quickly start the required services:

- **Neo4j Docker:**

  ```bash
  docker compose up
  ```

  This will start the Neo4j Docker service and related components.

- **FalkorDB Docker:**

  ```bash
  docker compose --profile falkordb up
  ```

  This will start the FalkorDB Docker service and related components.

## Reference MCP and REST servers

The `mcp_server` and `server` directories contain reference implementations of an MCP server and a REST server. These
servers show how to put Graphiti behind a protocol. These servers are not production deployments.

> [!WARNING]
> The reference servers have no authentication, no authorization, and no prompt-injection protection. These omissions
> are intentional. Do not expose the reference servers to an untrusted network.

The reference servers have these limits:

- The servers do not authenticate callers. Any caller can read, change, or delete data in any `group_id`.
- The servers do not detect or block prompt injection. The servers send episode content and tool input to the
  configured LLM without a filter.
- The example Docker Compose files use default database credentials.

Security reports about these limits are out of scope. Pull requests that add authentication, authorization, or
prompt-injection filters to the reference servers are also out of scope. For more information, see the
[security policy scope](SECURITY.md#scope).

For a production deployment, use one of these options:

- Use the `graphiti-core` library in your own service. Your service must supply authentication, authorization, tenant
  isolation, and input controls.
- Use [Zep](https://www.getzep.com), the unified context layer for enterprises, which is built on Graphiti. Zep is
  available as a managed service or in your own cloud (BYOC). For a comparison, see [Zep vs Graphiti](#zep-vs-graphiti).

### MCP Server

The `mcp_server` directory contains a reference Model Context Protocol (MCP) server for Graphiti. This server
allows AI assistants to interact with Graphiti's context graph capabilities through the MCP protocol.

Key features of the MCP server include:

- Episode management (add, retrieve, delete)
- Entity management and relationship handling
- Semantic and hybrid search capabilities
- Group management for organizing related data
- Graph maintenance operations

The MCP server supports Docker deployment with FalkorDB (default) or Neo4j.
workflows.

For detailed setup instructions and usage examples, see the [MCP server README](mcp_server/README.md).

### REST Service

The `server` directory contains a reference REST service for the Graphiti API. The service uses FastAPI.

Please see the [server README](server/README.md) for more information.

## Optional Environment Variables

In addition to the Neo4j and OpenAi-compatible credentials, Graphiti also has a few optional environment variables.
If you are using one of our supported models, such as Anthropic or Voyage models, the necessary environment variables
must be set.

### Neo4j fulltext candidate limit

`GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT` optionally caps how many hits Neo4j's
fulltext index returns per search before Graphiti applies search filters,
ordering and the final limit. It is unset by default, which keeps exact recall.
Use it to bound hot-term queries on large graphs, accepting that filtered-out
top hits can hide valid lower-ranked results. See
[docs/neo4j-fulltext-candidate-limit.md](docs/neo4j-fulltext-candidate-limit.md)
for semantics, the Neo4j 5.26 analysis and the synthetic benchmark.

### Database Configuration

Database names are configured directly in the driver constructors:

- **Neo4j**: Database name defaults to `neo4j` (hardcoded in Neo4jDriver)
- **FalkorDB**: Database name defaults to `default_db` (hardcoded in FalkorDriver)

Graphiti requires a driver: create one and pass it as `graph_driver`.

#### Neo4j with Custom Database Name

```python
from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver

# Create a Neo4j driver with custom database name
driver = Neo4jDriver(
    uri="bolt://localhost:7687",
    user="neo4j",
    password="password",
    database="my_custom_database"  # Custom database name
)

# Pass the driver to Graphiti
graphiti = Graphiti(graph_driver=driver)
```

#### FalkorDB with Custom Database Name

```python
from graphiti_core import Graphiti
from graphiti_core.driver.falkordb_driver import FalkorDriver

# Create a FalkorDB driver with custom database name
driver = FalkorDriver(
    host="localhost",
    port=6379,
    username="falkor_user",  # Optional
    password="falkor_password",  # Optional
    database="my_custom_graph"  # Custom database name
)

# Or use embedded FalkorDB Lite (requires Python 3.12+)
# from redislite.async_falkordb_client import AsyncFalkorDB
# falkordb_client = AsyncFalkorDB(dbfilename='/path/to/database.db')
# driver = FalkorDriver(falkor_db=falkordb_client)

# Pass the driver to Graphiti
graphiti = Graphiti(graph_driver=driver)
```

#### Amazon Neptune

```python
from graphiti_core import Graphiti
from graphiti_core.driver.neptune_driver import NeptuneDriver

# Create a Neptune driver
driver = NeptuneDriver(
    host='<NEPTUNE_ENDPOINT>',
    aoss_host='<AMAZON_OPENSEARCH_SERVERLESS_HOST>',
    port=8182,      # Optional, defaults to 8182
    aoss_port=443,  # Optional, defaults to 443
)

# Pass the driver to Graphiti
graphiti = Graphiti(graph_driver=driver)
```

Contributing a new graph backend? See [Adding a graph driver](CONTRIBUTING.md#adding-a-graph-driver).

## Using Graphiti with Azure OpenAI

Graphiti supports Azure OpenAI for both LLM inference and embeddings using Azure's OpenAI v1 API compatibility layer.

### Quick Start

```python
from openai import AsyncOpenAI
from graphiti_core import Graphiti
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient

# Initialize Azure OpenAI client using the standard OpenAI client
# with Azure's v1 API endpoint
azure_client = AsyncOpenAI(
    base_url="https://your-resource-name.openai.azure.com/openai/v1/",
    api_key="your-api-key",
)

# Create LLM and Embedder clients
llm_client = AzureOpenAILLMClient(
    azure_client=azure_client,
    config=LLMConfig(model="gpt-5-mini")  # Your Azure deployment name
)
llm_runtime = LLMRuntime(model=LLMTransport(llm_client).model("gpt-5-mini"))
embedder_client = AzureOpenAIEmbedderClient(
    azure_client=azure_client,
    model="text-embedding-3-small"  # Your Azure embedding deployment name
)

# Initialize Graphiti with Azure OpenAI clients
graphiti = Graphiti(
    graph_driver=Neo4jDriver(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password",
    ),
    llm_runtime=llm_runtime,
    embedder=embedder_client,
)

# Now you can use Graphiti with Azure OpenAI
```

**Key Points:**

- Use the standard `AsyncOpenAI` client with Azure's v1 API endpoint format:
  `https://your-resource-name.openai.azure.com/openai/v1/`
- The deployment names (e.g., `gpt-5-mini`, `text-embedding-3-small`) should match your Azure OpenAI deployment names
- See `examples/azure-openai/` for a complete working example

Make sure to replace the placeholder values with your actual Azure OpenAI credentials and deployment names.

## Using Graphiti with Google Gemini

Graphiti supports Google's Gemini models for LLM inference, embeddings, and cross-encoding/reranking. To use Gemini,
you'll need to configure the LLM client, embedder, and the cross-encoder with your Google API key.

Install Graphiti:

```bash
uv add "graphiti-core[google-genai]"

# or

pip install "graphiti-core[google-genai]"
```

```python
from graphiti_core import Graphiti
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.llm_client.gemini_client import GeminiClient, LLMConfig
from graphiti_core.embedder.gemini import GeminiEmbedder, GeminiEmbedderConfig
from graphiti_core.cross_encoder.gemini_reranker_client import GeminiRerankerClient

# Google API key configuration
api_key = "<your-google-api-key>"

gemini = LLMTransport(GeminiClient(config=LLMConfig(api_key=api_key)))

# Initialize Graphiti with Gemini clients
graphiti = Graphiti(
    graph_driver=Neo4jDriver(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password",
    ),
    llm_runtime=LLMRuntime(model=gemini.model("gemini-3.6-flash")),
    embedder=GeminiEmbedder(
        config=GeminiEmbedderConfig(
            api_key=api_key,
            embedding_model="gemini-embedding-001"
        )
    ),
    cross_encoder=GeminiRerankerClient(
        config=LLMConfig(
            api_key=api_key,
            model="gemini-2.5-flash-lite"
        )
    )
)

# Now you can use Graphiti with Google Gemini for all components
```

The Gemini reranker uses the `gemini-2.5-flash-lite` model by default, which is optimized for
cost-effective and low-latency classification tasks. It uses the same boolean classification approach as the OpenAI
reranker, leveraging Gemini's log probabilities feature to rank passage relevance.

## Using Graphiti with OpenAI-compatible providers and local LLMs

Graphiti can use any OpenAI-compatible `/v1` endpoint for LLM inference via `OpenAIGenericClient` — both **hosted
providers** (DeepSeek, Together, OpenRouter, Fireworks, etc.) and **local servers** (Ollama, vLLM, llama.cpp, LM
Studio). Local servers are ideal for privacy-focused applications or avoiding API costs. The example below uses Ollama;
for any other provider, point `base_url` at its endpoint and set the appropriate `api_key` and `model`.

**Note:** Use `OpenAIGenericClient` (not `OpenAIClient`) for these endpoints. It is optimized for local models with a
higher default max token limit (16K vs 8K) and handles structured outputs across compatible providers.

Install the models:

```bash
ollama pull deepseek-r1:7b # LLM
ollama pull nomic-embed-text # embeddings
```

```python
from graphiti_core import Graphiti
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

# Configure Ollama LLM client
llm_config = LLMConfig(
    api_key="ollama",  # Ollama doesn't require a real API key, but some placeholder is needed
    model="deepseek-r1:7b",
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
)

llm_client = OpenAIGenericClient(config=llm_config)
llm_runtime = LLMRuntime(model=LLMTransport(llm_client).model("deepseek-r1:7b"))

# Initialize Graphiti with Ollama clients
graphiti = Graphiti(
    graph_driver=Neo4jDriver(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password",
    ),
    llm_runtime=llm_runtime,
    embedder=OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key="ollama",  # Placeholder API key
            embedding_model="nomic-embed-text",
            embedding_dim=768,
            base_url="http://localhost:11434/v1",
        )
    ),
    cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
)

# Now you can use Graphiti with local Ollama models
```

Ensure Ollama is running (`ollama serve`) and that you have pulled the models you want to use.

### Structured output and small models

Graphiti depends on structured (JSON) output for entity/edge extraction and deduplication, and works best with models
and providers that reliably honor it (OpenAI, Anthropic, Gemini). Reliability varies across OpenAI-compatible providers and
especially on smaller or local models, so `OpenAIGenericClient` exposes a `structured_output_mode`:

- `"json_schema"` (default): requests native structured output via `response_format`. Best on capable models and
  providers that enforce the schema via constrained decoding.
- `"json_object"`: requests plain-JSON mode and injects the schema into the prompt instead. Use this for
  providers/models that don't reliably honor `json_schema` — including some local servers that accept the `json_schema`
  request but don't actually constrain output to it, where `json_object` can be *more* reliable.

When using smaller or local models:

- Prefer the most capable model you can run. Very small models frequently emit JSON that doesn't match the requested
  schema, which surfaces as extraction failures.
- Responses wrapped in Markdown ` ```json ` code fences are stripped automatically.
- Keep `max_coroutines` low (see [above](#default-to-low-concurrency-llm-provider-429-rate-limit-errors)) — local
  servers and some providers have limited concurrency.

## Identity properties

Use `identity_properties` to match entities by one or more attributes. Each entity type must exist in
`entity_types`, and each identity property must be a field on that type. Graphiti extracts these fields
before it resolves nodes. This lookup is supported by Neo4j and FalkorDB.

After you create a `Graphiti` instance, pass the entity model and its identity fields to `add_episode`:

```python
from datetime import datetime, timezone

from pydantic import BaseModel

from graphiti_core.nodes import EpisodeType


class Person(BaseModel):
    email: str


await graphiti.add_episode(
    name='Conversation',
    episode_body='Alex uses alex@example.com.',
    source_description='chat',
    reference_time=datetime.now(timezone.utc),
    source=EpisodeType.message,
    group_id='support-team',
    entity_types={'Person': Person},
    identity_properties={'Person': ['email']},
)
```

## Entity and edge type hierarchies

Declare a parent with `__parent_entity_type__` or `__parent_edge_type__`. The value must match a key
in the corresponding type dictionary. Graphiti will extract the top-level type, then classify it as
a subtype when the parent has valid children.

```python
from datetime import datetime, timezone
from typing import ClassVar

from pydantic import BaseModel

from graphiti_core.nodes import EpisodeType


class Person(BaseModel):
    name: str


class Employee(BaseModel):
    __parent_entity_type__: ClassVar[str] = 'Person'
    role: str


entity_types = {'Person': Person, 'Employee': Employee}

class RelatedTo(BaseModel):
    pass


class WorksOn(BaseModel):
    __parent_edge_type__: ClassVar[str] = 'RELATED_TO'


edge_types = {'RELATED_TO': RelatedTo, 'WORKS_ON': WorksOn}

# Pass both dictionaries to add_episode or add_episode_bulk.
await graphiti.add_episode(
    name='Work update',
    episode_body='Mira joined the platform team.',
    source_description='chat',
    reference_time=datetime.now(timezone.utc),
    source=EpisodeType.message,
    group_id='support-team',
    entity_types=entity_types,
    edge_types=edge_types,
)
```

## LLM Runtime and Configurable Prompts

``llm_runtime`` is the only LLM parameter of ``Graphiti``. The runtime owns the provider
clients, the default model, the per-prompt model routes, and the prompt text. When you do
not pass a runtime, Graphiti uses an ``OpenAIClient`` with its default model.

Create one ``LLMTransport`` for each provider client. Each ``LLMModel`` binds a provider
model ID to one transport:

```python
from graphiti_core import Graphiti
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.llm_client.anthropic_client import AnthropicClient

anthropic = LLMTransport(AnthropicClient())
graphiti = Graphiti(graph_driver=driver, llm_runtime=LLMRuntime(model=anthropic.model('claude-haiku-5-5')))
```

To change the prompt text, pass ``prompt_overrides`` (or a full ``library``) to the
runtime. Override callables must return ``ChatPrompt`` (system + user). Response schemas
are fixed and not overridable:

```python
from graphiti_core.llm_client import LLMPromptOverrides, LLMRuntime, LLMTransport, OpenAIClient
from graphiti_core.prompts import ChatPrompt, SystemMessage, UserMessage

def custom_extract_message(context: dict) -> ChatPrompt:
    return ChatPrompt(
        system=SystemMessage(content='Extract entities for my domain.'),
        user=UserMessage(content=str(context.get('episode_content', ''))),
    )

openai = LLMTransport(OpenAIClient())
runtime = LLMRuntime(
    model=openai.model('gpt-6-luna'),
    prompt_overrides=LLMPromptOverrides(
        extract_nodes=LLMPromptOverrides.ExtractNodes(extract_message=custom_extract_message),
    ),
)

graphiti = Graphiti(graph_driver=driver, llm_runtime=runtime)
```

Unspecified prompts keep the built-in defaults. Each override must return
``ChatPrompt(system=..., user=...)``. Unicode handling is applied via
``ChatPrompt.as_messages()``. ``create_prompt_library(overrides)`` makes a
``ChatPromptLibrary`` that you can pass as ``LLMRuntime(library=...)``.

To route prompts across providers, add ``PromptRoutes``. An unrouted prompt uses the
default model:

```python
from typing import Literal

from graphiti_core import Graphiti
from graphiti_core.llm_client.anthropic_client import AnthropicClient
from graphiti_core.llm_client import (
    LLMRuntime,
    LLMTransport,
    OpenAIClient,
    PromptRoutes,
)

OpenAIModels = Literal['gpt-5.1', 'gpt-5-nano']
openai = LLMTransport[OpenAIModels](
    OpenAIClient(),
    models=['gpt-5.1', 'gpt-5-nano'],
)

AnthropicModels = Literal['claude-sonnet-5', 'claude-haiku-5-5']
anthropic = LLMTransport[AnthropicModels](
    AnthropicClient(),
    models=['claude-sonnet-5', 'claude-haiku-5-5'],
)

main = openai.model('gpt-5.1')
nano = openai.model('gpt-5-nano')
haiku = anthropic.model('claude-haiku-5-5')
runtime = LLMRuntime(
    model=main,
    routes=PromptRoutes(
        extract_nodes=PromptRoutes.ExtractNodes(extract_attributes=nano),
        dedupe_edges=PromptRoutes.DedupeEdges(
            resolve_edge=haiku,
        ),
    ),
)

graphiti = Graphiti(graph_driver=driver, llm_runtime=runtime)
```

``LLMModel`` does not have a ``small_id`` field, and ``LLMConfig.small_model`` does not
select a model. The selected model ID controls provider calls. A routed prompt uses that
model ID. An unrouted prompt uses the default model ID. Route prompts that need a smaller
model to that model explicitly.

GLiNER2 binds model objects at initialization. It does not support per-prompt
model routing. See ``spec/llm-runtime.md`` for the runtime API.

### Jev dedupe

JevClient routes node dedupe and edge resolution to TypeSafe Jev. Set
``JEV_API_KEY`` before you create the client. The duplicate threshold defaults
to 0.7. The contradiction threshold defaults to 0.8.

Jev is a decision model. It answers typed questions with probabilities. It
does not generate text. Use a general LLM as the default model. Route only
``dedupe_nodes.nodes`` and ``dedupe_edges.resolve_edge`` to Jev. Do not use Jev
for extraction, summaries, or other generation tasks.

TypeSafe hosts the Jev API. Graphiti sends dedupe prompt content to TypeSafe.
See the [FalkorDB Jev dedupe example](examples/jev/) for a runnable example.

```python
from graphiti_core import Graphiti
from graphiti_core.llm_client import (
    JevClient,
    LLMRuntime,
    LLMTransport,
    OpenAIClient,
    PromptRoutes,
    jev_prompt_overrides,
)

openai = LLMTransport(OpenAIClient(), models=['gpt-6-luna'])
jev = LLMTransport(JevClient(), models=['jev-latest'])
jev_dedupe = jev.model('jev-latest', prompt_overrides=jev_prompt_overrides())

runtime = LLMRuntime(
    model=openai.model('gpt-6-luna'),
    routes=PromptRoutes(
        dedupe_nodes=PromptRoutes.DedupeNodes(nodes=jev_dedupe),
        dedupe_edges=PromptRoutes.DedupeEdges(resolve_edge=jev_dedupe),
    ),
)
graphiti = Graphiti(graph_driver=driver, llm_runtime=runtime)
```

### OpenAI Decisions dedupe

``OpenAIDecisionsClient`` routes node dedupe and edge resolution to the OpenAI
Decisions API. Use a general LLM as the default model. A decision model
answers typed questions with probabilities and does not generate text. Do not
use it for extraction, summaries, or other generation tasks.

See the [OpenAI Decisions FalkorDB example](examples/openai_decisions/) for a
runnable example.

## Concurrent Ingestion for One Graph

By default, Graphiti ingests the episodes of one graph (`group_id`) one at a time, because each episode must see
the entities and the facts of the episodes before it. Concurrent ingestion is an opt-in mode that runs the
extraction and the resolution of up to `window` episodes of one graph at the same time. Each episode then commits
in the order of its `add_episode` call. At the commit, Graphiti compares the result of the episode with the commits
that the analysis did not see, and repairs only the items that collide.

```python
from graphiti_core import Graphiti
from graphiti_core.ingestion import ConcurrentIngestionConfig

graphiti = Graphiti(
    graph_driver=driver,
    concurrent_ingestion=ConcurrentIngestionConfig(window=4),
)
group_id = 'support-team'

# Start the calls in the order of the episodes. Each call returns after its commit and its enrichment.
results = await asyncio.gather(
    *[graphiti.add_episode(**episode, group_id=group_id) for episode in episodes]
)
```

Notes:

- The mode is off when `concurrent_ingestion` is `None`. Serial ingestion is then the same as before.
- `enabled_for_group` selects the graphs that use the mode. The other graphs use serial ingestion.
- `window` is the number of episodes of one graph that are in progress at one time. Each episode also uses up to
  `max_coroutines` concurrent LLM calls, so the mode can send `window x max_coroutines` calls at one time.
  Decrease one of the two values if your LLM provider returns `429` rate limit errors.
- The default state store is in memory and is for one process. `SQLiteIngestionStateStore` keeps the state in a
  file, so that more than one process on one machine can ingest into the same graph. A host application can supply
  its own store with the `IngestionStateStore` interface.
- `identity_properties` works in this mode. Give the same value in each call for one graph, because the commit of a
  recovered unit uses the value of the call that recovers it.
- The graph of a window larger than 1 can be different from the graph of serial ingestion, because the LLM sees the
  episodes in a different context. The mode does not guarantee an equal graph.
- The tests of this mode run on an in-memory graph and on embedded FalkorDB. The mode is not tested on Neo4j or
  Amazon Neptune.

See the [specification](spec/concurrent-group-ingestion.md) for the design, the phase functions for a host
application with its own orchestration, the telemetry, and the limits. See the
[example](examples/concurrent_ingestion/) for a script that ingests a JSONL file with serial or concurrent
ingestion.

## Documentation

- [Guides and API documentation](https://help.getzep.com/graphiti).
- [Quick Start](https://help.getzep.com/graphiti/graphiti/quick-start)
- [Building an agent with LangChain's LangGraph and Graphiti](https://help.getzep.com/graphiti/integrations/lang-graph-agent)

## Versioning and maintenance

Graphiti uses semantic versioning starting with 1.0.0. Breaking changes will appear only in a new major version.
Minor versions from 1.1 onward will add features and internal changes without breaking the public API.

After 1.0.0, 0.x versions will receive no new features or bug fixes. The final 0.x minor line, 0.32.x, will receive
CVE security patches only. We will release these patches as patch versions. Versions before 0.32 will receive no
patches.

You can stay on a 0.x version. There is no forced migration or service cutoff. The 1.0 migration guide is
[MIGRATION.md](MIGRATION.md).

This policy applies only to Graphiti. The Zep SDKs have their own support policy. The Graphiti team will announce the
end date for 0.32.x security patches in this README.

## Telemetry

Graphiti collects anonymous usage statistics to help us understand how the framework is being used and improve it for
everyone. We believe transparency is important, so here's exactly what we collect and why.

### What We Collect

When you initialize a Graphiti instance, we collect:

- **Anonymous identifier**: A randomly generated UUID stored locally in `~/.cache/graphiti/telemetry_anon_id`
- **System information**: Operating system, Python version, and system architecture
- **Graphiti version**: The version you're using
- **Configuration choices**:
  - LLM provider type (OpenAI, Azure, Anthropic, etc.)
  - Database backend (Neo4j, FalkorDB, Amazon Neptune Database or Neptune Analytics)
  - Embedder provider (OpenAI, Azure, Voyage, etc.)

### What We Don't Collect

We are committed to protecting your privacy. We **never** collect:

- Personal information or identifiers
- API keys or credentials
- Your actual data, queries, or graph content
- IP addresses or hostnames
- File paths or system-specific information
- Any content from your episodes, nodes, or edges

### Why We Collect This Data

This information helps us:

- Understand which configurations are most popular to prioritize support and testing
- Identify which LLM and database providers to focus development efforts on
- Track adoption patterns to guide our roadmap
- Ensure compatibility across different Python versions and operating systems

By sharing this anonymous information, you help us make Graphiti better for everyone in the community.

### View the Telemetry Code

The Telemetry code [may be found here](graphiti_core/telemetry/telemetry.py).

### How to Disable Telemetry

Telemetry is **opt-out** and can be disabled at any time. To disable telemetry collection:

**Option 1: Environment Variable**

```bash
export GRAPHITI_TELEMETRY_ENABLED=false
```

**Option 2: Set in your shell profile**

```bash
# For bash users (~/.bashrc or ~/.bash_profile)
echo 'export GRAPHITI_TELEMETRY_ENABLED=false' >> ~/.bashrc

# For zsh users (~/.zshrc)
echo 'export GRAPHITI_TELEMETRY_ENABLED=false' >> ~/.zshrc
```

**Option 3: Set for a specific Python session**

```python
import os

os.environ['GRAPHITI_TELEMETRY_ENABLED'] = 'false'

# Then initialize Graphiti as usual
from graphiti_core import Graphiti

graphiti = Graphiti(graph_driver=driver)
```

Telemetry is automatically disabled during test runs (when `pytest` is detected).

### Technical Details

- Telemetry uses PostHog for anonymous analytics collection
- All telemetry operations are designed to fail silently - they will never interrupt your application or affect Graphiti
  functionality
- The anonymous ID is stored locally and is not tied to any personal information

## Contributing

We encourage and appreciate all forms of contributions, whether it's code, documentation, addressing GitHub Issues, or
helping others on GitHub. For detailed guidelines on code contributions, please refer
to [CONTRIBUTING](CONTRIBUTING.md).

## Support

Open a [GitHub issue](https://github.com/getzep/graphiti/issues) to ask questions, report bugs, or discuss Graphiti.
