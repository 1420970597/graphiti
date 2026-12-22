# Repository Guidelines

This file covers two scopes. Rules described as repository-wide are contributor requirements that apply to anyone working in this repository, including upstream contributors. Rules marked **this fork** or **this session** describe the active business-development engagement on `1420970597/graphiti` and are not universal defaults; do not carry them into upstream contributions, other forks, or unrelated sessions.

## Project Structure & Module Organization
Graphiti's core library lives under `graphiti_core/`, split into domain modules such as `nodes.py`, `edges.py`, and `search/` for retrieval pipelines. The `graphiti_core/models/` directory contains per-provider query strings. Database drivers in `graphiti_core/driver/` support Neo4j, FalkorDB, and Neptune. Additional core modules include `cross_encoder/` (reranking via BGE, OpenAI, and Gemini), `telemetry/` (OpenTelemetry tracing), `namespaces/` (namespace management), and `migrations/` (database migrations). Service adapters and API glue reside in `server/graph_service/`, while the MCP integration lives in `mcp_server/` (with its own `src/`, `tests/`, `config/`, and `docker/` subdirectories). Shared assets sit in `images/` and `examples/`. Tests cover the core package via `tests/` with configuration in `conftest.py` and `pyproject.toml`. Specifications live in `spec/`, and CLA signatures are in `signatures/`. Tooling manifests live at the repo root, including `pyproject.toml`, `Makefile`, and deployment compose files.

## Build, Test, and Development Commands
- Build and run project tooling in `app-dev` using `docker-compose.dev.yml`; do not use host Python/uv processes to debug or test project code.
- `docker compose -f docker-compose.dev.yml run --rm app-dev make format`: run Ruff import sorting and formatting in the development container.
- `docker compose -f docker-compose.dev.yml run --rm app-dev make lint`: run Ruff and Pyright in the development container.
- `docker compose -f docker-compose.dev.yml --profile integration up -d neo4j`: start the Neo4j test dependency.
- `docker compose -f docker-compose.dev.yml run --rm app-dev make test`: run the standard unit tests in the development container. Neo4j must be running because this target does not disable it.
- `docker compose -f docker-compose.dev.yml run --rm app-dev uv run pytest tests/path/test_file.py`: run a targeted test in the development container.
- `docker compose -f docker-compose.dev.yml run --rm app-dev make check`: run format, lint, and test in the development container.
- Start database dependencies with Compose profiles in `docker-compose.dev.yml`, not host-installed database services.

## Git Workflow

Repository-wide safeguards:
- Before editing, inspect `git status --short`, the current branch, and the relevant diff. Preserve existing user changes and keep unrelated work out of the task.
- Use a task branch for new implementation work when the worktree permits it. Do not move or discard existing uncommitted changes to create a branch.
- Make small, task-scoped commits with imperative messages after the relevant checks pass. Stage explicit paths, inspect the staged diff, and do not amend, rebase, or force-push user commits.
- Never force-push or overwrite another contributor's commits.
- Run `git diff --check` and inspect `git status --short` before handing work back.

This fork and this session (active business development):
- The authoritative remote for this fork is `https://github.com/1420970597/graphiti`. Verify that both the fetch and push URLs of `origin` are exactly that URL before every fetch or push. This is this fork's convention; upstream contributors work against their own fork and the upstream repository.
- During active business development on this fork, push completed task-scoped commits to the current task branch after container checks pass. This auto-push convention belongs to this engagement and is not a repository-wide expectation for other contributors.

## Agent Roles and Model Selection

This section describes this fork's current engagement only. The concrete provider, model, and reasoning options are session configuration, not repository requirements, and they change between sessions; do not treat any model name written in a past issue or commit as current.
- A planning and review agent handles planning, architecture, task instructions, review, and adjudication of review findings.
- An implementation agent handles implementation, container-based execution, and Git operations.
- The review agent reviews the implementation agent's changes and test evidence, then gives focused follow-up instructions when corrections are needed.
- The implementation agent must follow the Git safeguards above, stage explicit paths, inspect the staged diff, and verify `origin` before every push. The review agent must review the resulting branch and commit before the work is reported complete.

Confirm the selected provider, model, and reasoning option on delegated work. If a requested provider or model is unavailable, report that limitation and do not claim it was used.

## Container Development and Deployment
- Container use is mandatory for application debugging, tests, and deployment. Use `Dockerfile.dev` and `docker-compose.dev.yml` for local source-mounted development and tests.
- Build the development image with `docker compose -f docker-compose.dev.yml build app-dev`. Run repository checks with `docker compose -f docker-compose.dev.yml run --rm app-dev make <target>`.
- Run linters, test commands, and application processes inside containers. Host commands may manage Git and Docker, inspect logs, or edit files, but must not launch project Python services or tests directly.
- Business page network mapping (this fork's business topology): business web services listen on `0.0.0.0` inside their containers, and business Compose page mappings use an explicit `0.0.0.0:HOST:CONTAINER` binding so the pages can be inspected from authorized hosts or networks. This mapping is not a general exposure requirement: the stack must only be reachable from authorized hosts or trusted network ranges, enforced with the host firewall or equivalent network policy, and a loopback override should be used when remote access is not needed. The development Vite server on 5173 proxies `/api`, so any client that can reach 5173 can also use login, bearer session credentials, and every authenticated API request; the API's `127.0.0.1` host mapping does not isolate it. Production front-end exposure terminates TLS at an outer reverse proxy and must be limited by host firewall. See the development and deployment sections of `spec/business_deployment.md`, which record these Vite proxy and TLS/firewall trust boundaries (issue #175).
- Run deployment builds from the checked-out source with Docker/Compose. Every business service must have an explicit image build, health check, configuration/secrets contract, and persistent storage declarations where needed.
- Keep development and production Compose configurations separate. Do not deploy development bind mounts, test credentials, debug tools, or the reference server's unauthenticated routes to production.
- The B/S business application does not include `mcp_server` in its runtime or deployment topology. Keep this independent Graphiti reference integration isolated unless product requirements explicitly add an MCP client workflow.

## Coding Style & Naming Conventions
Python code uses 4-space indentation, 100-character lines, and prefers single quotes as configured in `pyproject.toml`. Modules, files, and functions stay snake_case; Pydantic models in `graphiti_core/nodes.py` and `graphiti_core/edges.py` use PascalCase with explicit type hints. Keep side-effectful code inside drivers or adapters (`graphiti_core/driver`, `graphiti_core/cross_encoder`, `graphiti_core/utils`) and rely on pure helpers elsewhere. Run `make format` before committing to normalize imports and docstring formatting.

## Testing Guidelines
Author tests alongside features under `tests/`, naming files `test_<feature>.py` and functions `test_<behavior>`. Integration test files use the `_int` suffix (e.g., `test_edge_int.py`, `test_node_int.py`). Use `@pytest.mark.integration` for database-reliant scenarios so CI can gate them; `make test` excludes these by default. Async tests run automatically via `asyncio_mode = auto` in `pyproject.toml`. Reproduce regressions with a failing test first and validate them using `docker compose -f docker-compose.dev.yml run --rm app-dev uv run pytest -k "pattern"`. Start required backing services with the Compose profiles documented below. The `mcp_server/` has its own separate test suite under `mcp_server/tests/` and is outside the business application deployment scope.

## Prompt Changes and Evaluation Data
When you change a prompt in `graphiti_core/prompts/` to improve an evaluation score, do not copy evaluation data into the prompt. Evaluation data is each row of a dev split, a held-out split, a gold set, a benchmark, or a training dataset, and production or customer data. Do not put text, names, entities, facts, or answers from a row into the prompt, and do not put a paraphrase or the structure of a row into the prompt. Write each example yourself, with invented names and facts. Fix a failure with a general rule, not with the content of the failed item. A score from a prompt that contains copied content is not valid. The rule applies only to the text that is hardcoded in a prompt function: the template text, the instructions, and the examples. It does not apply to the `context` values that code passes to a prompt function at run time. For example, `tests/evals/eval_e2e_graph_building.py` passes the episodes and the baseline and candidate extraction results to `prompt_library.eval.eval_add_episode_results`, and this is correct.

## Business Requirements Constraints
When implementing the document-to-graph and LLM training-data preparation requirements, follow `spec/llm_training_data_preparation_requirements.md`. Treat that specification as the source of truth for the application workflow, data models, formats, and acceptance criteria. Graphiti core is a graph framework; do not imply that PDF/OCR ingestion, scenario management, dataset generation, or export already exists unless the implementation provides it.

- Accept user-provided documents and scenario data without source-type admission gates. Preserve user-declared source, rights, and usage metadata.
- Preserve source provenance through document parsing, OCR or image interpretation, chunking, graph ingestion, retrieval, generated samples, and exports. Facts and generated claims must remain traceable to document/page evidence or versioned scenario fields. Keep corpus and graph scopes isolated unless a caller explicitly authorizes cross-scope access.
- Store reusable scenario templates separately from instantiated scenarios. Version template edits, retain the exact template and data snapshot referenced by each job, validate configured initial situation and force data, and never silently mutate a snapshot already used for generation.
- Generate questions against configured graph coverage goals and retrieved evidence. Report uncovered areas and unsupported questions. Do not claim exhaustive coverage when the configured budget or coverage policy is incomplete.
- Keep generation, teacher scoring, human review, and export as traceable stages. Record model, prompt/template, rubric, evidence, and dataset-schema versions. Do not place unreviewed or rejected samples in a production export by default. Validate Alpaca, ShareGPT, GRPO Parquet, and DPO output against the selected versioned schema.
- Treat `think` as explicitly configured, template-generated dataset content. Preserve its association with the question, evidence, and answer, and support datasets that omit it.
- All business-facing pages must follow the OpenUI design and interaction conventions specified by the requirements. Reuse the pinned project integration and components consistently across scenario management, graph/document workflows, generation, review, and export pages.
- Do not weaken provenance, versioning, review gates, or export validation to simplify an implementation. Add or update tests for these invariants when changing the relevant application code.

## Commit & Pull Request Guidelines
Commits use an imperative, present-tense summary (for example, `add async cache invalidation`) optionally suffixed with the PR number as seen in history (`(#927)`). Squash fixups and keep unrelated changes isolated. Pull requests should include: a concise description, linked tracking issue, notes about schema or API impacts, and screenshots or logs when behavior changes. Confirm `make lint` and `make test` pass locally, and update docs or examples when public interfaces shift.

## Cursor Cloud specific instructions

The startup update script may install host dependencies for editor support. Run all project checks and Python processes in the development container. Set `GRAPHITI_TELEMETRY_ENABLED=false` in containers to avoid PostHog network calls.

### Graph databases (Neo4j + FalkorDB via Compose)
Docker has no systemd here. Start the daemon manually once per VM with `sudo dockerd > /tmp/dockerd.log 2>&1 &`, then start databases through the development Compose file:
- `docker compose -f docker-compose.dev.yml --profile integration up -d neo4j falkordb`
- Neo4j is available to app containers at `neo4j:7687` and FalkorDB at `falkordb:6379`.

### Tests (non-obvious)
- `make test` does NOT set `DISABLE_NEO4J`, so the `graph_driver` fixture stays parametrized on Neo4j and requires the `neo4j` Compose service. Start it with the integration profile before running `make test` in `app-dev`.
- The authoritative, fully-green no-DB unit gate is the CI command in `.github/workflows/unit_tests.yml` (`DISABLE_NEO4J=1 DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1` plus the `--ignore` list). The DB-backed unit tests are the `database-integration-tests` job in the same file (needs Neo4j + FalkorDB, uses mock LLMs, no API key).
- `server/` and `mcp_server/` test suites are live end-to-end tests marked `integration`; they self-skip with exit code 5 when `OPENAI_API_KEY` is unset. This skip is expected, not a failure.

### Running the services (dev mode)
The root `docker-compose.yml` starts the existing reference REST server and a graph database. It is not the authenticated business application described in the requirements. Python services must run inside their Compose containers. The MCP server is an independent reference package and is outside the B/S business deployment scope.

### Backend gotcha
The FalkorDB async driver drops the connection ("Connection closed by server") when Graphiti issues concurrent queries on one connection (e.g. the gather inside `Graphiti.search`). For local hybrid-search work, prefer the Neo4j backend, which handles concurrent queries reliably.
