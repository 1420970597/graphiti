#!/usr/bin/env bash
set -euo pipefail

# Validate business Compose interpolation and env_file delivery using synthetic,
# secret-free values only. This script never reads or modifies repository .env
# or .llm_config files.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

work="$(mktemp -d "${TMPDIR:-/tmp}/graphiti-business-compose-check.XXXXXX")"
trap 'rm -rf "$work"' EXIT
chmod 700 "$work"

count_config() {
  local file="$1"
  local expected="$2"
  local pattern="$3"
  local actual
  actual="$(grep -F -c -- "$pattern" "$file" || true)"
  if [ "$actual" -ne "$expected" ]; then
    printf 'expected %s occurrence(s) of %s in %s, got %s\n' \
      "$expected" "$pattern" "$file" "$actual" >&2
    exit 1
  fi
}

cat > "$work/business.env" <<'EOF'
VCS_REF=ci-placeholder-ref
LLM_API_KEY='ci-$-key # with spaces'
LLM_BASE_URL=https://example.invalid/v1
LLM_MODEL_ID='ci-$$-model'
EMBEDDING_MODEL_ID=
EMBEDDING_API_KEY=
EMBEDDING_BASE_URL=
EMBEDDING_DIM=4096
GRAPHITI_EMBEDDING_MODEL=ci-$$-embedding
NEO4J_USER=neo4j
NEO4J_PASSWORD='ci-$-neo4j # pass'
GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT=5000
BUSINESS_AUTH_BOOTSTRAP_USERNAME="ci-\$-admin # x"
BUSINESS_AUTH_BOOTSTRAP_PASSWORD='ci-$-bootstrap # pass'
BUSINESS_GRAPH_INGESTION_STATE_PATH=
BUSINESS_GRAPH_INGESTION_WINDOW=9
BUSINESS_WORKER_CONCURRENCY=7
BUSINESS_PAGE_ENRICHMENT_CONCURRENCY=3
BUSINESS_JOB_ACTIVE_LIMIT=9
BUSINESS_JOB_ACTOR_ACTIVE_LIMIT=4
BUSINESS_MODEL_CALL_CONCURRENCY=5
BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY=2
BUSINESS_MODEL_CALL_ACTOR_WINDOW_LIMIT=11
BUSINESS_MODEL_CALL_ACTOR_WINDOW_SECONDS=120
BUSINESS_CODE_VERSION=ci-placeholder
BUSINESS_WEB_PORT=8080
EOF

env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  docker compose -p graphiti-business-config-check --env-file "$work/business.env" \
    -f docker-compose.business.yml config --format json > "$work/business.json"

# The web UI host bind is configurable and defaults to every interface.
# Loopback is the documented local-only mode behind a same-host TLS proxy;
# an explicit interface and port must reach the published mapping unchanged.
tr -d '[:space:]' < "$work/business.json" > "$work/business.compact.json"
grep -F -q -- '"host_ip":"0.0.0.0","target":8080,"published":"8080"' "$work/business.compact.json" \
  || { printf 'web must publish 0.0.0.0:8080:8080 when BUSINESS_WEB_BIND is unset\n' >&2; exit 1; }
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  BUSINESS_WEB_BIND=127.0.0.1 \
  docker compose -p graphiti-business-loopback-check --env-file "$work/business.env" \
    -f docker-compose.business.yml config --format json > "$work/loopback.json"
tr -d '[:space:]' < "$work/loopback.json" > "$work/loopback.compact.json"
grep -F -q -- '"host_ip":"127.0.0.1","target":8080,"published":"8080"' "$work/loopback.compact.json" \
  || { printf 'BUSINESS_WEB_BIND=127.0.0.1 must publish the web port on loopback only\n' >&2; exit 1; }
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  BUSINESS_WEB_BIND=192.0.2.10 BUSINESS_WEB_PORT=9443 \
  docker compose -p graphiti-business-external-check --env-file "$work/business.env" \
    -f docker-compose.business.yml config --format json > "$work/external.json"
tr -d '[:space:]' < "$work/external.json" > "$work/external.compact.json"
grep -F -q -- '"host_ip":"192.0.2.10","target":8080,"published":"9443"' "$work/external.compact.json" \
  || { printf 'BUSINESS_WEB_BIND and BUSINESS_WEB_PORT must reach the published web port\n' >&2; exit 1; }

# Compose config output escapes each literal $ as $$ for round-tripping.
count_config "$work/business.json" 2 '"LLM_API_KEY": "ci-$$-key # with spaces"'
count_config "$work/business.json" 2 '"LLM_MODEL_ID": "ci-$$$$-model"'
count_config "$work/business.json" 2 '"GRAPHITI_EMBEDDING_MODEL": "ci-$$-embedding"'
count_config "$work/business.json" 2 '"NEO4J_PASSWORD": "ci-$$-neo4j # pass"'
count_config "$work/business.json" 1 '"BUSINESS_AUTH_BOOTSTRAP_USERNAME": "ci-$$-admin # x"'
count_config "$work/business.json" 1 '"BUSINESS_AUTH_BOOTSTRAP_PASSWORD": "ci-$$-bootstrap # pass"'
count_config "$work/business.json" 2 '"BUSINESS_GRAPH_INGESTION_WINDOW": "9"'
count_config "$work/business.json" 2 '"BUSINESS_GRAPH_INGESTION_STATE_PATH": ""'
count_config "$work/business.json" 1 '"BUSINESS_WORKER_CONCURRENCY": "7"'
count_config "$work/business.json" 1 '"BUSINESS_PAGE_ENRICHMENT_CONCURRENCY": "3"'
count_config "$work/business.json" 1 '"BUSINESS_JOB_ACTIVE_LIMIT": "9"'
count_config "$work/business.json" 1 '"BUSINESS_JOB_ACTOR_ACTIVE_LIMIT": "4"'
count_config "$work/business.json" 1 '"BUSINESS_MODEL_CALL_CONCURRENCY": "5"'
count_config "$work/business.json" 1 '"BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY": "2"'
count_config "$work/business.json" 1 '"BUSINESS_MODEL_CALL_ACTOR_WINDOW_LIMIT": "11"'
count_config "$work/business.json" 1 '"BUSINESS_MODEL_CALL_ACTOR_WINDOW_SECONDS": "120"'
count_config "$work/business.json" 1 '"BUSINESS_AUDIT_READ_SAMPLE_RATE": "1.0"'
count_config "$work/business.json" 1 '"NEO4J_AUTH": "neo4j/ci-$$-neo4j # pass"'
count_config "$work/business.json" 2 '"GRAPHITI_TELEMETRY_ENABLED": "false"'
# The opt-in Neo4j fulltext cap reaches both API and worker; unset stays empty.
count_config "$work/business.json" 2 '"GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT": "5000"'
# API and worker keep sharing one backend image and one persistent /data volume.
count_config "$work/business.json" 2 '"image": "graphiti-business-backend:local"'
count_config "$work/business.json" 2 '"source": "business_data"'

# The web proxy mounts the inert tracked trust snippet read-only by default;
# no forwarded header is trusted until a deployment points the setting at its
# own snippet listing the actual outer proxy.
count_config "$work/business.json" 1 '"target": "/etc/nginx/snippets/trusted-proxies.conf"'
count_config "$work/business.json" 1 "\"source\": \"$repo_root/frontend/trusted-proxies.conf\""
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  BUSINESS_TRUSTED_PROXIES_FILE="$work/deployment-trusted-proxies.conf" \
  docker compose -p graphiti-business-trusted-proxy-check --env-file "$work/business.env" \
    -f docker-compose.business.yml config --format json > "$work/trusted-proxy.json"
count_config "$work/trusted-proxy.json" 1 '"target": "/etc/nginx/snippets/trusted-proxies.conf"'
count_config "$work/trusted-proxy.json" 1 "\"source\": \"$work/deployment-trusted-proxies.conf\""
# A bad BUSINESS_TRUSTED_PROXIES_FILE must fail before web starts instead of
# letting Docker create a same-named directory that nginx cannot include.
count_config "$work/business.json" 1 '"create_host_path": false'
count_config "$work/trusted-proxy.json" 1 '"create_host_path": false'

# The preflight accepts unset or a readable regular file and rejects a
# relative path, a missing path, and a directory with an actionable message.
trusted_proxies_check="$repo_root/scripts/check_business_trusted_proxies.sh"
env -i PATH="$PATH" HOME="${HOME:-/tmp}" bash "$trusted_proxies_check" \
  > "$work/trusted-proxies-unset.stdout"
grep -F -q 'unset or empty' "$work/trusted-proxies-unset.stdout"
printf '# synthetic trusted proxy snippet\n' > "$work/trusted-proxies-file.conf"
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  BUSINESS_TRUSTED_PROXIES_FILE="$work/trusted-proxies-file.conf" \
  bash "$trusted_proxies_check" > "$work/trusted-proxies-file.stdout"
grep -F -q "$work/trusted-proxies-file.conf" "$work/trusted-proxies-file.stdout"
mkdir -p "$work/trusted-proxies-dir"
expect_trusted_proxies_reject() {
  local value="$1" expected="$2"
  if env -i PATH="$PATH" HOME="${HOME:-/tmp}" BUSINESS_TRUSTED_PROXIES_FILE="$value" \
    bash "$trusted_proxies_check" > "$work/trusted-proxies.stdout" \
    2> "$work/trusted-proxies.stderr"; then
    printf 'expected BUSINESS_TRUSTED_PROXIES_FILE=%s to be rejected\n' "$value" >&2
    exit 1
  fi
  if ! grep -F -q -- "$expected" "$work/trusted-proxies.stderr"; then
    cat "$work/trusted-proxies.stderr" >&2
    printf 'expected %s in the rejection of %s\n' "$expected" "$value" >&2
    exit 1
  fi
}
expect_trusted_proxies_reject 'relative/trusted-proxies.conf' 'absolute host path'
expect_trusted_proxies_reject "$work/missing-trusted-proxies.conf" 'does not exist'
expect_trusted_proxies_reject "$work/trusted-proxies-dir" 'regular file'

# Every long-running business service keeps bounded Docker logs and an explicit
# pids cap with headroom. Compose normalizes service pids_limit into the deploy
# limit, so the rendered form is deploy.resources.limits.pids. The logging
# counts are 5: four services plus the preserved top-level x-bounded-logging
# anchor definition.
count_config "$work/business.json" 5 '"driver": "json-file"'
count_config "$work/business.json" 5 '"max-size": "10m"'
count_config "$work/business.json" 5 '"max-file": "3"'
count_config "$work/business.json" 1 '"pids": 512'
count_config "$work/business.json" 1 '"pids": 1024'
count_config "$work/business.json" 1 '"pids": 256'
count_config "$work/business.json" 1 '"pids": 2048'

# Neo4j memory defaults follow the vendor recommendation for the 4G cgroup,
# and /logs persists on its own named volume with explicit GC rotation.
count_config "$work/business.json" 1 '"NEO4J_server_memory_heap_initial__size": "2G"'
count_config "$work/business.json" 1 '"NEO4J_server_memory_heap_max__size": "2G"'
count_config "$work/business.json" 1 '"NEO4J_server_memory_pagecache_size": "512M"'
count_config "$work/business.json" 1 '"NEO4J_server_logs_gc_rotation_size": "20M"'
count_config "$work/business.json" 1 '"NEO4J_server_logs_gc_rotation_keep__number": "5"'
count_config "$work/business.json" 1 '"source": "neo4j_logs"'
count_config "$work/business.json" 1 '"target": "/logs"'

# Shell environment overrides --env-file and is inserted without dotenv expansion.
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  LLM_API_KEY='shell$value # x' \
  NEO4J_PASSWORD='shell$$value # y' \
  GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT=2500 \
  BUSINESS_AUDIT_READ_SAMPLE_RATE=0 \
  BUSINESS_NEO4J_HEAP_SIZE=1536M \
  BUSINESS_NEO4J_PAGE_CACHE_SIZE=768M \
  BUSINESS_NEO4J_GC_LOG_MAX_SIZE=10M \
  BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER=3 \
  docker compose -p graphiti-business-shell-check --env-file "$work/business.env" \
    -f docker-compose.business.yml config --format json > "$work/shell.json"
count_config "$work/shell.json" 2 '"LLM_API_KEY": "shell$$value # x"'
count_config "$work/shell.json" 2 '"NEO4J_PASSWORD": "shell$$$$value # y"'
count_config "$work/shell.json" 2 '"GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT": "2500"'
count_config "$work/shell.json" 1 '"NEO4J_server_memory_heap_initial__size": "1536M"'
count_config "$work/shell.json" 1 '"NEO4J_server_memory_heap_max__size": "1536M"'
count_config "$work/shell.json" 1 '"NEO4J_server_memory_pagecache_size": "768M"'
count_config "$work/shell.json" 1 '"NEO4J_server_logs_gc_rotation_size": "10M"'
count_config "$work/shell.json" 1 '"NEO4J_server_logs_gc_rotation_keep__number": "3"'
# An explicit 0 skips eligible read audits on the API's allowlisted endpoint.
# The unset default above keeps full audit coverage.
count_config "$work/shell.json" 1 '"BUSINESS_AUDIT_READ_SAMPLE_RATE": "0"'

# The tracked example is intentionally incomplete: secrets and first-run admin
# inputs stay empty, so an unedited copy must fail closed with a fixed message.
grep -q '^LLM_API_KEY=$' .env.business.example
grep -q '^LLM_MODEL_ID=$' .env.business.example
grep -q '^BUSINESS_WORKER_CONCURRENCY=4$' .env.business.example
grep -q '^BUSINESS_MODEL_CALL_CONCURRENCY=4$' .env.business.example
grep -q '^BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY=1$' .env.business.example
grep -q '^BUSINESS_MODEL_CALL_ACTOR_WINDOW_LIMIT=30$' .env.business.example
grep -q '^BUSINESS_MODEL_CALL_ACTOR_WINDOW_SECONDS=900$' .env.business.example
grep -q '^BUSINESS_GRAPH_INGESTION_WINDOW=4$' .env.business.example
grep -q '^BUSINESS_GRAPH_INGESTION_STATE_PATH=$' .env.business.example
grep -q '^BUSINESS_TRUSTED_PROXIES_FILE=$' .env.business.example
grep -q '^NEO4J_PASSWORD=$' .env.business.example
grep -q '^BUSINESS_NEO4J_HEAP_SIZE=2G$' .env.business.example
grep -q '^BUSINESS_NEO4J_PAGE_CACHE_SIZE=512M$' .env.business.example
grep -q '^BUSINESS_NEO4J_GC_LOG_MAX_SIZE=20M$' .env.business.example
grep -q '^BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER=5$' .env.business.example
grep -q '^GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT=$' .env.business.example
grep -q '^BUSINESS_WEB_BIND=127.0.0.1$' .env.business.example
grep -q '^BUSINESS_WEB_PORT=8080$' .env.business.example
grep -q '^BUSINESS_AUTH_BOOTSTRAP_USERNAME=$' .env.business.example
grep -q '^BUSINESS_AUTH_BOOTSTRAP_PASSWORD=$' .env.business.example
if env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  docker compose -p graphiti-business-example-check \
    --env-file .env.business.example -f docker-compose.business.yml config --quiet \
    > "$work/example.stdout" 2> "$work/example.stderr"; then
  printf 'the unedited .env.business.example must not configure the business stack\n' >&2
  exit 1
fi
# The unedited example is missing both required secrets. Compose iterates a Go
# map, so either one may be reported first; accept either fixed diagnostic.
if ! grep -F -q -- 'required variable LLM_API_KEY is missing a value: provide LLM_API_KEY through the deployment secret manager' "$work/example.stderr" \
  && ! grep -F -q -- 'required variable NEO4J_PASSWORD is missing a value: provide NEO4J_PASSWORD through the deployment secret manager' "$work/example.stderr"; then
  cat "$work/example.stderr" >&2
  printf 'unexpected diagnostic for the unedited .env.business.example\n' >&2
  exit 1
fi

# Development Compose with the isolated test override resets env_file.
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  docker compose -p graphiti-business-dev-test-check --env-file "$work/business.env" \
    -f docker-compose.dev.yml -f docker-compose.test.yml --profile integration \
    config --format json > "$work/dev-test.json"
count_config "$work/dev-test.json" 1 '"BUSINESS_WORKER_CONCURRENCY": "7"'
count_config "$work/dev-test.json" 1 '"BUSINESS_PAGE_ENRICHMENT_CONCURRENCY": "3"'
count_config "$work/dev-test.json" 1 '"BUSINESS_AUTH_BOOTSTRAP_USERNAME": "ci-$$-admin # x"'
count_config "$work/dev-test.json" 3 '"GRAPHITI_TELEMETRY_ENABLED": "false"'

# Development Compose env_file delivery from synthetic files in a temporary project copy.
mkdir -p "$work/dev/frontend"
cp docker-compose.dev.yml "$work/dev/docker-compose.dev.yml"
cat > "$work/dev/.llm_config" <<'EOF'
LLM_BASE_URL=https://example.invalid/v1
LLM_API_KEY='dev-$-key # with spaces'
LLM_MODEL_ID='dev-$$-model'
EMBEDDING_MODEL_ID=
EMBEDDING_API_KEY=
EMBEDDING_BASE_URL=
EOF
cat > "$work/dev/.env" <<'EOF'
BUSINESS_AUTH_BOOTSTRAP_USERNAME='dev-$-admin # spaces'
BUSINESS_AUTH_BOOTSTRAP_PASSWORD="dev-\$-bootstrap # spaces"
BUSINESS_WORKER_CONCURRENCY=7
BUSINESS_PAGE_ENRICHMENT_CONCURRENCY=3
BUSINESS_CODE_VERSION=ci-placeholder
EOF
env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
  docker compose -p graphiti-business-dev-check -f "$work/dev/docker-compose.dev.yml" \
    --profile integration config --format json > "$work/dev.json"

# Development exposure and dependency handling stay explicit: Vite is
# intentionally reachable on 0.0.0.0 for authorized hosts/networks and proxies
# authenticated /api, the API's direct port stays loopback, and npm ci installs
# into a named volume instead of the host checkout.
tr -d '[:space:]' < "$work/dev.json" > "$work/dev.compact.json"
grep -F -q -- '"host_ip":"0.0.0.0","target":5173,"published":"5173"' "$work/dev.compact.json" \
  || { printf 'web-dev must publish 0.0.0.0:5173:5173\n' >&2; exit 1; }
grep -F -q -- '"host_ip":"127.0.0.1","target":8000,"published":"8010"' "$work/dev.compact.json" \
  || { printf 'business-api direct port must stay loopback-only at 127.0.0.1:8010\n' >&2; exit 1; }
count_config "$work/dev.json" 1 '"npm ci'
count_config "$work/dev.json" 0 '"npm install'
count_config "$work/dev.json" 1 '"source": "frontend_node_modules"'
count_config "$work/dev.json" 1 '"target": "/workspace/frontend/node_modules"'
count_config "$work/dev.json" 1 '"frontend_node_modules": {'
count_config "$work/dev.json" 3 '"LLM_API_KEY": "dev-$$-key # with spaces"'
count_config "$work/dev.json" 3 '"LLM_MODEL_ID": "dev-$$$$-model"'
count_config "$work/dev.json" 1 '"BUSINESS_AUTH_BOOTSTRAP_USERNAME": "dev-$$-admin # spaces"'
count_config "$work/dev.json" 1 '"BUSINESS_AUTH_BOOTSTRAP_PASSWORD": "dev-$$-bootstrap # spaces"'
count_config "$work/dev.json" 1 '"BUSINESS_WORKER_CONCURRENCY": "7"'
count_config "$work/dev.json" 1 '"BUSINESS_PAGE_ENRICHMENT_CONCURRENCY": "3"'
count_config "$work/dev.json" 3 '"GRAPHITI_TELEMETRY_ENABLED": "false"'
