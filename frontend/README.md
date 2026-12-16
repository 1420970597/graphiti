# Graphiti business frontend

This is the React 19 browser application for the modular business workspace. Operational pages use the official OpenUI React controls and styles for tables, inputs, forms, buttons, feedback, tabs, and status tags. OpenUI is a generative UI runtime and component-library contract, not a fixed product design system.

The OpenUI integration is pinned to `@openuidev/react-ui@0.20.6` and `@openuidev/react-lang@1.3.0`. Business forms, tables, status tags, notices, tabs, and controls use the official React UI package. The generation page also includes the official `Renderer` with a small business component library defined in `src/openui-runtime.jsx`. The API does not yet return an OpenUI Lang response, so the page displays an empty state instead of synthesized model output. The app and any future server prompt must use the same component-library version and schema.

## Connected workflows

- Scenario template list/search, create, version, and publish use the authenticated `/api/v1/scenarios/templates` API.
- PDF, DOC, DOCX, TXT, Markdown, and HTML/HTM registration and listing use `/api/v1/documents`. Non-PDF formats preserve their supported document structure and locators. Source authorization, corpus, graph scope, and file hash remain visible in the workflow.
- Unresolved PDF pages are shown by page number. Each OCR/image enrichment call requires a separate confirmation before it is sent to the server-side vision model.
- Graph ingestion with unresolved pages requires a separate explicit confirmation. The request sets `allow_unresolved_pages=true` and the UI explains that unrecognized page content is omitted.
- Generation creates a scenario snapshot from a published template, creates a server task, invokes the task generation API, and reads authorized tasks from the server task list.
- Review reads persisted samples and evidence, submits at least two candidates with a versioned rubric to the configured teacher model, and records explicit human approval or rejection. Optional DPO chosen/rejected selections refer to scored candidate answers.
- Dataset export downloads the binary or text response from the server. The UI shows the approved sample count and export history. The service rechecks source provenance, approval status, and schema, then records a manifest for each export.
- Multi-turn generation and dataset quality evaluation remain future work. The current generation workflow produces single-turn samples.

The browser stores the business access token in `sessionStorage` only. It does not contain model credentials. The workflow records source provenance and binds generation tasks to versioned scenario snapshots. Generation, teacher scoring, and export requests show a confirmation before content is submitted.

## Container development

Start the frontend and business API from the repository root:

```sh
docker compose -f docker-compose.dev.yml up web-dev business-api
```

The Vite development server binds to `0.0.0.0:5173` and is available from the Docker host at `http://<host-address>:5173`. Its `/api` proxy targets the `business-api` Compose service. The development token is intended for trusted development networks only. To build in the development container:

```sh
docker compose -f docker-compose.dev.yml run --rm web-dev npm ci
docker compose -f docker-compose.dev.yml run --rm web-dev npm run build
```

The production static image is built by `Dockerfile` from the pinned npm lockfile. From this directory:

```sh
docker build -t graphiti-business-ui .
```
