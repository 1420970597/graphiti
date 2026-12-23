# graph-service

Graph service is a fast api server implementing the [graphiti](https://github.com/getzep/graphiti) package.

> **Security:** This server is a reference implementation. Do not use the server as a production deployment. The server has no authentication, no authorization, and no prompt-injection protection. These omissions are intentional. Any caller can read, change, or delete all graph data. Do not expose the server to an untrusted network. For production options, see [Reference MCP and REST servers](../README.md#reference-mcp-and-rest-servers). For the security scope, see the [security policy scope](../SECURITY.md#scope).

The examples in this README bind the server to `127.0.0.1`. Do not bind it to `0.0.0.0` or publish its port on an
untrusted network; the server has no authentication or authorization.

## Container Releases

The FastAPI server container is automatically built and published to Docker Hub when a `v*.*.*` tag is pushed (the same tags that publish `graphiti-core` to PyPI).

**Image:** `zepai/graphiti`

**Available tags:**
- `latest` - Latest stable release
- `0.30.2` - Specific version (matches graphiti-core version)

**Platforms:** linux/amd64, linux/arm64

The automated release workflow:
1. Triggers on `v*.*.*` tag pushes (and can be run manually via `workflow_dispatch`)
2. Waits for that `graphiti-core` version to be available on PyPI
3. Builds multi-platform Docker image
4. Tags with version number and `latest`
5. Pushes to Docker Hub

Only stable releases are built automatically (pre-release versions are skipped).

## Configuration

`Settings` reads these variables from the environment or from the `.env` file in the directory you start the
service from (see `server/.env.example`):

- `OPENAI_API_KEY`: Required by `Settings`; real ingest and search need a valid key.
- `OPENAI_BASE_URL`: Optional OpenAI-compatible API URL.
- `MODEL_NAME`: Optional LLM model name.
- `DB_BACKEND`: Database backend, `neo4j` (default) or `falkordb`.
- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`: Required when `DB_BACKEND=neo4j`.
- `FALKORDB_HOST` (default `localhost`), `FALKORDB_PORT` (default `6379`), `FALKORDB_DATABASE`
  (default `default_db`): Used when `DB_BACKEND=falkordb`.

`PORT` is not a service setting. The service does not read it; pass Uvicorn's `--port` option instead.

## Running Locally (from source)

Start in the repository root and enter `server/` in step 1. Keep that working directory for the remaining
steps so `Settings` reads the intended `.env` file and Uvicorn can locate `graph_service.main:app`.

Requirements:

- Python 3.11 or newer, with [uv](https://docs.astral.sh/uv/).
- A graph database: Neo4j 5.26 (`bolt://127.0.0.1:7687`) or FalkorDB (`127.0.0.1:6379`).
- An OpenAI-compatible API key.

1. Install the dependencies and this checkout of `graphiti-core`:

   ```bash
   cd server
   uv sync --extra dev  # Includes the FalkorDB driver. Neo4j-only users can run uv sync.
   uv pip install -e "..[falkordb]"  # FalkorDB. Neo4j-only users: uv pip install -e ..
   ```

   `uv.lock` pins a published `graphiti-core`, whose search API does not match the `graph_service`
   code in this checkout. The `uv pip install -e` command replaces it with the local package (plus
   the FalkorDB extra when needed). Re-run it after every `uv sync`.

2. Create the environment file and edit it:

   ```bash
   cp .env.example .env
   ```

   For FalkorDB:

   ```dotenv
   OPENAI_API_KEY=sk-your-key
   DB_BACKEND=falkordb
   FALKORDB_HOST=127.0.0.1
   FALKORDB_PORT=6379
   FALKORDB_DATABASE=default_db
   ```

   For Neo4j:

   ```dotenv
   OPENAI_API_KEY=sk-your-key
   DB_BACKEND=neo4j
   NEO4J_URI=bolt://127.0.0.1:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=password
   ```

   Variables already exported in your shell take precedence over `.env`.

3. Start a database. Use an existing instance, or from the repository root start one with the Compose file in
   this repository:

   ```bash
   docker compose up -d neo4j                         # 127.0.0.1:7474 (browser) and 127.0.0.1:7687 (bolt)
   docker compose --profile falkordb up -d falkordb   # 127.0.0.1:6379
   ```

4. Start the service. Uvicorn binds to `127.0.0.1` by default, which is the right interface for this
   unauthenticated reference server:

   ```bash
   uv run --no-sync uvicorn graph_service.main:app --host 127.0.0.1 --port 8000
   ```

   `--no-sync` is required: without it, `uv run` re-syncs the environment and replaces the checkout
   `graphiti-core` installed in step 1 with the locked PyPI release.

   To use a different port, change `--port`; setting `PORT` has no effect.

5. Verify the service:

   ```bash
   curl -fsS http://127.0.0.1:8000/healthcheck
   # {"status":"healthy"}

   curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/docs
   # 200
   ```

   Swagger UI is at `http://127.0.0.1:8000/docs` and ReDoc is at `http://127.0.0.1:8000/redoc`. Startup fails if
   `OPENAI_API_KEY` is missing or the configured database is unreachable.

## Running with Docker Compose

From the repository root, the `docker-compose.yml` in this repository builds and runs this service. Set
`OPENAI_API_KEY` in the repository-root `.env` (see `.env.example`) or in your shell first:

```bash
docker compose up -d --build graph                                    # Neo4j backend: http://127.0.0.1:8000
docker compose --profile falkordb up -d --build graph-falkordb        # FalkorDB backend: http://127.0.0.1:8001
```

The container always listens on port 8000 because the image command runs
`uvicorn graph_service.main:app --host 0.0.0.0 --port 8000`. The host-side mapping is loopback-only:
`127.0.0.1:8000:8000` for `graph` and `127.0.0.1:8001:8000` for `graph-falkordb`. To change the port you connect to,
edit the left side of the mapping; `PORT` has no effect. The Neo4j browser is at `http://127.0.0.1:7474`.

These Compose services build the image from this checkout by default. The image keeps the frozen
server dependency set and then installs this repository's `graphiti-core` over it non-editably, so
the container runs the local core code instead of a PyPI release. The `graph-falkordb` image
installs the `falkordb` extra, which requires `falkordb>=1.8` even though `server/uv.lock` still
resolves 1.6.1. To check what a built image contains:

```bash
docker compose run --rm --no-deps graph python -c \
  "import importlib.metadata as m, graphiti_core; print(graphiti_core.__file__, m.version('graphiti-core'))"
```

The path is under `/app/.venv`, not `/src`, and the version matches the root `pyproject.toml`.
To build from a published `graphiti-core` release instead of this checkout, set
`GRAPHITI_VERSION` to a release compatible with this server checkout. The server uses
`Graphiti.search(limit=...)` and expects `SearchResults`. Older releases that use
`num_results` and return a list can install successfully but fail at search. The release
workflow passes the same build argument.

```bash
GRAPHITI_VERSION=<version> docker compose build graph
```

To use the published image in your own Compose setup instead:

```yaml
services:
  graph:
    image: zepai/graphiti:latest
    ports:
      - "127.0.0.1:8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - NEO4J_URI=bolt://neo4j:7687
      - NEO4J_USER=${NEO4J_USER}
      - NEO4J_PASSWORD=${NEO4J_PASSWORD}
  neo4j:
    image: neo4j:5.26
    ports:
      - "127.0.0.1:7474:7474"
      - "127.0.0.1:7687:7687"
    volumes:
      - neo4j_data:/data
    environment:
      - NEO4J_AUTH=${NEO4J_USER}/${NEO4J_PASSWORD}

volumes:
  neo4j_data:
```

## Routes

Pass a group ID on each route that reads or changes group data. On Neo4j, `POST /clear` clears the
whole database. On FalkorDB, each group has a separate graph, and `POST /clear` clears only the
configured graph (`FALKORDB_DATABASE`). Use `DELETE /group/{group_id}` to delete the data of a group.

| Method and route | Group parameter |
| --- | --- |
| `POST /messages` | `group_id` in the request body |
| `POST /entity-node` | `group_id` in the request body |
| `GET /entity-edge/{uuid}` | Required `group_id` query parameter |
| `DELETE /entity-edge/{uuid}` | Required `group_id` query parameter |
| `DELETE /episode/{uuid}` | Required `group_id` query parameter |
| `GET /episodes/{group_id}` | `group_id` in the path |
| `POST /search` | Required, non-empty `group_ids` list in the request body |
| `POST /get-memory` | `group_id` in the request body |
| `POST /clear` | No group parameter; clears the whole Neo4j database or the configured FalkorDB graph |
| `DELETE /group/{group_id}` | `group_id` in the path |

The search routes return facts from the `edges` field of Graphiti search results.
