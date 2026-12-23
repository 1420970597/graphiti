#!/usr/bin/env bash
set -euo pipefail

# Opt-in full production-Compose topology smoke for the business B/S stack.
#
# This is the executable verification slice for business TODO 9.11/9.12 on a
# disposable local project. It builds the exact tracked checkout into per-run
# backend/frontend images, boots docker-compose.business.yml with synthetic
# credentials, and checks health, config injection, isolation, persistence and
# the absence of non-business services or development material. It is not
# wired into default CI because it builds both images and runs the whole stack.
#
# Usage (from the repository root):
#   bash scripts/check_business_production_topology_smoke.sh
#
# Environment knobs, all optional:
#   BUSINESS_SMOKE_BUILD_NETWORK        Passed to `docker build --network` (for
#                                       hosts whose default bridge is absent).
#   BUSINESS_SMOKE_WAIT_TIMEOUT         Compose health wait in seconds (900).
#   BUSINESS_SMOKE_APPLICATION_SUBNET   Explicit subnet (10.99.100.0/24).
#   BUSINESS_SMOKE_PROVIDER_SUBNET      Explicit subnet (10.99.101.0/24).
#   BUSINESS_SMOKE_GRAPH_SUBNET         Explicit subnet (10.99.102.0/24).
#   BUSINESS_SMOKE_DUMP_LOGS_ON_FAILURE 1 to print service logs after a failure.
#
# Every credential is generated per run and passed only through a 0600 env file
# and process environments; the script never prints a credential value. Compose
# reads the archived checkout, every Docker call shares one resolved endpoint,
# and all containers, volumes, networks and per-run images are scoped to the
# run's exact project label or image tags and removed at the end.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

build_network="${BUSINESS_SMOKE_BUILD_NETWORK:-}"
wait_timeout="${BUSINESS_SMOKE_WAIT_TIMEOUT:-900}"
application_subnet="${BUSINESS_SMOKE_APPLICATION_SUBNET-10.99.100.0/24}"
provider_subnet="${BUSINESS_SMOKE_PROVIDER_SUBNET-10.99.101.0/24}"
graph_subnet="${BUSINESS_SMOKE_GRAPH_SUBNET-10.99.102.0/24}"
dump_logs_on_failure="${BUSINESS_SMOKE_DUMP_LOGS_ON_FAILURE:-0}"

work=""
project=""
backend_image=""
frontend_image=""
run_tag=""

# Best-effort teardown for the EXIT trap. It only targets this run's exact
# Compose project label and per-run image tags; the strict leftover check in
# the main flow runs separately.
cleanup() {
  set +e
  local ids
  if [ -n "$project" ]; then
    if command -v compose >/dev/null 2>&1; then
      compose down -v --timeout 10 >/dev/null 2>&1
    fi
    ids="$(docker_cmd docker ps -aq --filter "label=com.docker.compose.project=$project" 2>/dev/null)" \
      && [ -n "$ids" ] && docker_cmd docker rm -f $ids >/dev/null 2>&1
    ids="$(docker_cmd docker network ls -q --filter "label=com.docker.compose.project=$project" 2>/dev/null)" \
      && [ -n "$ids" ] && docker_cmd docker network rm $ids >/dev/null 2>&1
    ids="$(docker_cmd docker volume ls -q --filter "label=com.docker.compose.project=$project" 2>/dev/null)" \
      && [ -n "$ids" ] && docker_cmd docker volume rm $ids >/dev/null 2>&1
  fi
  if [ -n "$backend_image" ]; then
    docker_cmd docker image rm -f "$backend_image" >/dev/null 2>&1
  fi
  if [ -n "$frontend_image" ]; then
    docker_cmd docker image rm -f "$frontend_image" >/dev/null 2>&1
  fi
  if [ -n "$work" ]; then
    rm -rf "$work"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

fail() {
  printf 'business production topology smoke failed: %s\n' "$*" >&2
  if [ "$dump_logs_on_failure" = 1 ] && [ -n "$project" ]; then
    compose ps >&2 || true
    compose logs --no-color --tail 40 >&2 || true
  fi
  exit 1
}

log() {
  printf '%s\n' "$*"
}

expect_equal() {
  local actual="$1" expected="$2" description="$3"
  if [ "$actual" != "$expected" ]; then
    fail "$description: expected '$expected', got '$actual'"
  fi
}

random_hex() {
  openssl rand -hex "${1:-16}"
}

# --- Exact tracked checkout ------------------------------------------------
sha="$(git rev-parse --verify HEAD)"
short="${sha:0:12}"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  fail 'tracked working tree is dirty; commit the exact tested revision before running'
fi
if git ls-files | grep -E '(^|/)\.env($|\.)|(^|/)\.llm_config' | grep -v '\.example$' | grep -q .; then
  git ls-files | grep -E '(^|/)\.env($|\.)|(^|/)\.llm_config' | grep -v '\.example$' >&2
  fail 'tracked .env/.llm_config files must not exist'
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/graphiti-business-topology-smoke.XXXXXX")"
chmod 700 "$work"
mkdir -p "$work/src" "$work/home"

# One Docker endpoint for the whole run: build, Compose, inspection and
# cleanup must address the same daemon. Only an endpoint already configured in
# the inherited environment is preserved; every other variable is dropped.
docker_env=(PATH="$PATH" HOME="$work/home")
for name in DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG DOCKER_TLS_VERIFY DOCKER_CERT_PATH; do
  if [ -n "${!name:-}" ]; then
    docker_env+=("$name=${!name}")
  fi
done
docker_cmd() {
  env -i "${docker_env[@]}" "$@"
}

run_id="$(date -u +%Y%m%d%H%M%S)-$(random_hex 8)"
run_tag="smoke-${run_id}-${short}"
project="graphiti-business-topology-smoke-${run_id}"
backend_image="graphiti-business-backend:${run_tag}"
frontend_image="graphiti-business-ui:${run_tag}"

# Build only tracked files from the exact commit: untracked files, local .env
# files and checkout edits cannot leak into the images or the Compose run.
git archive --format=tar "$sha" | tar -x -C "$work/src"
[ -f "$work/src/docker-compose.business.yml" ] || fail 'exact checkout archive is incomplete'

# --- Synthetic per-run configuration (never printed) ----------------------
admin_user="smoke-admin-$(random_hex 4)"
admin_password="Smoke-${run_id}-$(random_hex 12)-Aa1!"
neo4j_password="$(random_hex 24)"
llm_api_key="smoke-llm-$(random_hex 16)"
embedding_api_key="smoke-embedding-$(random_hex 16)"
marker="SMOKE-MARKER-${run_id}"
code_version="smoke-${short}"

umask 077
cat > "$work/business.env" <<EOF
# Synthetic values for one disposable local smoke run. Never deployment data.
LLM_API_KEY=$llm_api_key
LLM_BASE_URL=http://127.0.0.1:9/v1
LLM_MODEL_ID=smoke-llm
EMBEDDING_MODEL_ID=smoke-embedding
EMBEDDING_API_KEY=$embedding_api_key
EMBEDDING_BASE_URL=http://127.0.0.1:9/v1
EMBEDDING_DIM=4096
NEO4J_USER=neo4j
NEO4J_PASSWORD=$neo4j_password
BUSINESS_AUTH_BOOTSTRAP_USERNAME=$admin_user
BUSINESS_AUTH_BOOTSTRAP_PASSWORD=$admin_password
BUSINESS_CODE_VERSION=$code_version
BUSINESS_TRUSTED_PROXIES_FILE=$work/trusted-proxies.conf
VCS_REF=$sha
EOF

cat > "$work/trusted-proxies.conf" <<'EOF'
# Deployment-owned snippet for the smoke run: trust no outer proxy.
EOF
# The unprivileged nginx user (101) must be able to read the mounted snippet.
chmod 644 "$work/trusted-proxies.conf"

cat > "$work/override.yml" <<EOF
services:
  business-api:
    image: $backend_image
    build: !reset null
  business-worker:
    image: $backend_image
    build: !reset null
  web:
    image: $frontend_image
    build: !reset null
    # The production topology publishes 8080; this smoke is reachable only
    # from inside the project's own networks.
    ports: !override []
networks:
  application:
    ipam:
      config:
        - subnet: $application_subnet
  provider_egress:
    ipam:
      config:
        - subnet: $provider_subnet
  graph:
    ipam:
      config:
        - subnet: $graph_subnet
EOF

compose() {
  docker_cmd docker compose -p "$project" --env-file "$work/business.env" \
    -f "$work/src/docker-compose.business.yml" -f "$work/override.yml" "$@"
}

exec_env=()
exec_flags=()
reset_exec_env() {
  exec_env=()
  exec_flags=()
}
set_exec_var() {
  exec_env+=("$1=$2")
  exec_flags+=(-e "$1")
}

compose_exec() {
  docker_cmd "${exec_env[@]}" docker compose -p "$project" --env-file "$work/business.env" \
    -f "$work/src/docker-compose.business.yml" -f "$work/override.yml" \
    exec -T "${exec_flags[@]}" "$@"
}

# Plain exec for services that only need their own container environment
# (Neo4j reads NEO4J_AUTH inside the container); no API session, admin or model
# credentials are forwarded there.
compose_exec_plain() {
  docker_cmd docker compose -p "$project" --env-file "$work/business.env" \
    -f "$work/src/docker-compose.business.yml" -f "$work/override.yml" \
    exec -T "$@"
}

run_in_api() {
  compose_exec business-api python -
}

# --- Build per-run images from the exact checkout -------------------------
build_args=()
if [ -n "$build_network" ]; then
  build_args+=(--network "$build_network")
fi
log "building backend image $backend_image from $sha"
if ! docker_cmd docker build "${build_args[@]}" \
  --build-arg "VCS_REF=$sha" --tag "$backend_image" \
  --file "$work/src/server/Dockerfile.business" "$work/src" \
  > "$work/backend-build.log" 2>&1; then
  tail -n 40 "$work/backend-build.log" >&2
  fail 'backend image build failed'
fi
log "building frontend image $frontend_image from $sha"
if ! docker_cmd docker build "${build_args[@]}" --tag "$frontend_image" \
  --file "$work/src/frontend/Dockerfile" "$work/src/frontend" \
  > "$work/frontend-build.log" 2>&1; then
  tail -n 40 "$work/frontend-build.log" >&2
  fail 'frontend image build failed'
fi

# --- Rendered topology invariants ----------------------------------------
expected_services=$'business-api\nbusiness-worker\nneo4j\nweb'
actual_services="$(compose config --services | sort)"
expect_equal "$actual_services" "$expected_services" \
  'production Compose must contain only the business services and Neo4j'
if compose config --services | grep -Eiq 'mcp|app-dev|reference|server|test'; then
  fail 'production Compose unexpectedly contains a development, test, reference or MCP service'
fi

compose config --format json > "$work/rendered.json"
if grep -q '"published"' "$work/rendered.json"; then
  fail 'rendered smoke topology must not publish host ports'
fi
grep -q '"network_mode": "host"' "$work/rendered.json" \
  && fail 'rendered topology must not use host networking'
grep -q '"privileged": true' "$work/rendered.json" \
  && fail 'rendered topology must not run privileged containers'
expect_equal "$(grep -F -c '"source": "business_data"' "$work/rendered.json")" 2 \
  'API and worker must share the business_data volume'
expect_equal "$(grep -F -c '"source": "neo4j_data"' "$work/rendered.json")" 1 \
  'Neo4j must use its own neo4j_data volume'
expect_equal "$(grep -F -c "\"image\": \"$backend_image\"" "$work/rendered.json")" 2 \
  'API and worker must share the per-run backend image'
expect_equal "$(grep -F -c "\"image\": \"$frontend_image\"" "$work/rendered.json")" 1 \
  'web must use the per-run frontend image'
expect_equal "$(grep -F -c '"VCS_REF"' "$work/rendered.json" || true)" 0 \
  'Compose must not inject VCS_REF into the runtime configuration'

# --- Boot the full production topology -----------------------------------
log "starting project $project"
if ! compose up -d --wait --wait-timeout "$wait_timeout" --no-build > "$work/up.log" 2>&1; then
  cat "$work/up.log" >&2
  fail 'production Compose topology did not become healthy'
fi

service_container() {
  local service="$1" container
  container="$(compose ps -q "$service")"
  [ -n "$container" ] || fail "container for $service not found"
  printf '%s' "$container"
}

wait_healthy() {
  local service="$1" container status deadline
  container="$(service_container "$service")"
  deadline=$((SECONDS + wait_timeout))
  while :; do
    status="$(docker_cmd docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$container")"
    [ "$status" = healthy ] && return 0
    [ "$SECONDS" -ge "$deadline" ] && fail "$service health is '$status', expected healthy"
    sleep 2
  done
}

for service in neo4j web business-api business-worker; do
  wait_healthy "$service"
done

# Network isolation: only the project's own networks, with the graph network
# internal and the two egress-capable networks kept as non-internal bridges.
expect_equal "$(docker_cmd docker network inspect "${project}_graph" --format '{{.Internal}}')" true \
  'graph network must be internal'
expect_equal "$(docker_cmd docker network inspect "${project}_application" --format '{{.Internal}}')" false \
  'application network must stay a non-internal bridge'
expect_equal "$(docker_cmd docker network inspect "${project}_provider_egress" --format '{{.Internal}}')" false \
  'provider_egress network must stay a non-internal bridge'

container_networks() {
  docker_cmd docker inspect --format \
    '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}}{{"\n"}}{{end}}' "$1" \
    | sed '/^$/d' | sort
}
expect_equal "$(container_networks "$(service_container web)")" "${project}_application" \
  'web network membership'
expect_equal "$(container_networks "$(service_container business-api)")" \
  "$(printf '%s\n' "${project}_application" "${project}_graph" | sort)" \
  'API network membership'
expect_equal "$(container_networks "$(service_container business-worker)")" \
  "$(printf '%s\n' "${project}_graph" "${project}_provider_egress" | sort)" \
  'worker network membership'
expect_equal "$(container_networks "$(service_container neo4j)")" "${project}_graph" \
  'Neo4j network membership'

for service in neo4j web business-api business-worker; do
  container="$(service_container "$service")"
  if [ -n "$(docker_cmd docker port "$container")" ]; then
    fail "$service unexpectedly publishes a host port"
  fi
  expect_equal "$(docker_cmd docker inspect --format '{{.HostConfig.Privileged}}' "$container")" false \
    "$service privileged flag"
done

# Non-root identities and read-only roots: the backend uses the fixed shared
# 10001 identity, the unprivileged nginx image uses 101, and Neo4j is the one
# documented exception to read_only.
expect_equal "$(compose_exec business-api id -u)" 10001 'API must run as the fixed non-root uid'
expect_equal "$(compose_exec business-worker id -u)" 10001 \
  'worker must run as the fixed non-root uid'
expect_equal "$(compose_exec web id -u)" 101 'web must run as the unprivileged nginx uid'
for service in web business-api business-worker; do
  expect_equal "$(docker_cmd docker inspect --format '{{.HostConfig.ReadonlyRootfs}}' "$(service_container "$service")")" \
    true "$service read-only root filesystem"
done
expect_equal "$(docker_cmd docker inspect --format '{{.HostConfig.ReadonlyRootfs}}' "$(service_container neo4j)")" \
  false 'Neo4j is documented as not read-only'

# Mounts: no checkout or workspace mount, only the declared named volumes and
# the deployment-owned trusted-proxies snippet.
business_volume="$(docker_cmd docker inspect --format \
  '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Name}}{{end}}{{end}}' \
  "$(service_container business-api)")"
[ -n "$business_volume" ] || fail 'API business_data mount not found'
expect_equal "$business_volume" "${project}_business_data" 'business_data volume name'
expect_equal "$(docker_cmd docker inspect --format \
  '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Name}}{{end}}{{end}}' \
  "$(service_container business-worker)")" "$business_volume" \
  'API and worker must mount the same business_data volume'
expect_equal "$(docker_cmd docker inspect --format \
  '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Name}}{{end}}{{end}}' \
  "$(service_container neo4j)")" "${project}_neo4j_data" 'neo4j_data volume name'
web_mounts="$(docker_cmd docker inspect --format '{{range .Mounts}}{{println .Type .Source .Destination}}{{end}}' \
  "$(service_container web)")"
expect_equal "$web_mounts" "bind $work/trusted-proxies.conf /etc/nginx/snippets/trusted-proxies.conf" \
  'web must only mount the deployment-owned proxy snippet'
for service in web business-api business-worker neo4j; do
  if docker_cmd docker inspect --format '{{range .Mounts}}{{println .Source}}{{end}}' \
    "$(service_container "$service")" | grep -Fq "$repo_root"; then
    fail "$service mounts the source checkout"
  fi
done

# Config injection and secret delivery, compared without printing values.
api_env="$(docker_cmd docker inspect --format '{{json .Config.Env}}' "$(service_container business-api)")"
worker_env="$(docker_cmd docker inspect --format '{{json .Config.Env}}' "$(service_container business-worker)")"
contains() {
  local haystack="$1" needle="$2"
  [[ "$haystack" == *"$needle"* ]]
}
contains "$api_env" "\"LLM_API_KEY=$llm_api_key\"" || fail 'API did not receive LLM_API_KEY'
contains "$api_env" "\"NEO4J_PASSWORD=$neo4j_password\"" \
  || fail 'API did not receive NEO4J_PASSWORD'
contains "$api_env" "\"BUSINESS_AUTH_BOOTSTRAP_PASSWORD=$admin_password\"" \
  || fail 'API did not receive the bootstrap password'
contains "$worker_env" "\"LLM_API_KEY=$llm_api_key\"" || fail 'worker did not receive LLM_API_KEY'
if contains "$worker_env" 'BUSINESS_AUTH_BOOTSTRAP_'; then
  fail 'worker must not receive bootstrap credentials'
fi
contains "$api_env" '"GRAPHITI_TELEMETRY_ENABLED=false"' \
  || fail 'API telemetry must be disabled'
contains "$api_env" "\"BUSINESS_CODE_VERSION=$code_version\"" \
  || fail 'API is missing the configured code version'
contains "$api_env" '"BUSINESS_DATABASE_PATH=/data/business.db"' \
  || fail 'API is missing the persisted database path'
contains "$api_env" '"BUSINESS_STORAGE_PATH=/data/documents"' \
  || fail 'API is missing the persisted storage path'
contains "$api_env" '"EMBEDDING_DIM=4096"' || fail 'API is missing the embedding dimension'

# --- Authenticated business round-trip through web/nginx ----------------
markdown="# Topology smoke notes

Synthetic local document for the production Compose smoke. ${marker}

- first item
- second item

中文段落：仅用于本地持久化与来源回读验证。
"
markdown_b64="$(printf '%s' "$markdown" | base64 -w 0)"

reset_exec_env
set_exec_var SMOKE_ADMIN_USER "$admin_user"
set_exec_var SMOKE_ADMIN_PASSWORD "$admin_password"
set_exec_var SMOKE_MARKER "$marker"
set_exec_var SMOKE_MARKDOWN_B64 "$markdown_b64"

log 'checking SPA, login and document registration through web/nginx'
phase1_output="$(run_in_api <<'PY'
import base64
import hashlib
import json
import os
import sys
import uuid
from urllib import error, request

BASE = 'http://web:8080'
EXPECTED_MARKDOWN = base64.b64decode(os.environ['SMOKE_MARKDOWN_B64'])
MARKER = os.environ['SMOKE_MARKER']


def fail(message):
    print('CHECK_FAILED=' + message)
    raise SystemExit(1)


def call(method, path, *, body=None, headers=None):
    req = request.Request(BASE + path, data=body, method=method, headers=headers or {})
    try:
        with request.urlopen(req, timeout=180) as response:
            return response.status, response.headers, response.read()
    except error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


status, headers, body = call('GET', '/')
if status != 200:
    fail(f'spa status {status}')
if b'<div id="app">' not in body:
    fail('spa root element missing')
for name in (
    'Content-Security-Policy',
    'X-Content-Type-Options',
    'X-Frame-Options',
    'Referrer-Policy',
    'Permissions-Policy',
):
    if not headers.get(name):
        fail('missing security header ' + name)

username = os.environ['SMOKE_ADMIN_USER']
password = os.environ['SMOKE_ADMIN_PASSWORD']
status, _, body = call(
    'POST',
    '/api/v1/auth/login',
    body=json.dumps({'username': username, 'password': password}).encode(),
    headers={'Content-Type': 'application/json'},
)
if status != 200:
    fail(f'login status {status}')
token = json.loads(body)['access_token']

fields = {
    'corpus_id': 'smoke-corpus',
    'group_id': 'smoke-graph',
    'title': 'Synthetic topology smoke',
    'author': 'Smoke Harness',
    'authorization_note': 'Synthetic local test data; no third-party content',
    'usage_note': 'Disposable local verification only',
}
boundary = '----smoke' + uuid.uuid4().hex
parts = []
for name, value in fields.items():
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    )
parts.append(
    (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        'filename="smoke-notes.md"\r\nContent-Type: text/markdown\r\n\r\n'
    ).encode()
    + EXPECTED_MARKDOWN
    + b'\r\n'
)
parts.append(f'--{boundary}--\r\n'.encode())
status, _, body = call(
    'POST',
    '/api/v1/documents',
    body=b''.join(parts),
    headers={
        'Authorization': 'Bearer ' + token,
        'Content-Type': 'multipart/form-data; boundary=' + boundary,
    },
)
if status != 201:
    fail(f'document registration status {status}')
summary = json.loads(body)
document_id = summary['document_id']
file_sha = hashlib.sha256(EXPECTED_MARKDOWN).hexdigest()
if summary['file_sha256'] != file_sha:
    fail('registration file hash does not match the uploaded bytes')

status, _, body = call(
    'GET', '/api/v1/documents/' + document_id, headers={'Authorization': 'Bearer ' + token}
)
if status != 200:
    fail(f'document read status {status}')
detail = json.loads(body)
if detail['file_sha256'] != file_sha:
    fail('stored manifest hash does not match the uploaded bytes')
if detail['corpus_id'] != fields['corpus_id'] or detail['group_id'] != fields['group_id']:
    fail('stored scope does not match the registration')
if detail['title'] != fields['title'] or detail['author'] != fields['author']:
    fail('stored metadata does not match the registration')
page_text = '\n'.join(page['text'] for page in detail['pages'])
block_text = '\n'.join(block['text'] for block in detail['source_blocks'])
chunk_text = '\n'.join(chunk['text'] for chunk in detail['chunks'])
if MARKER not in block_text:
    fail('marker missing from stored source blocks')
if MARKER not in chunk_text:
    fail('marker missing from stored chunks')
if detail['pages'] and MARKER not in page_text:
    fail('marker missing from stored pages')
if not detail['chunks']:
    fail('no chunks were produced')

status, _, _ = call(
    'GET', '/api/v1/documents/formats', headers={'Authorization': 'Bearer ' + token}
)
if status != 200:
    fail(f'formats status {status}')

print('TOKEN=' + token)
print('DOCUMENT_ID=' + document_id)
print('DOCUMENT_SHA256=' + file_sha)
print('CHUNK_COUNT=' + str(len(detail['chunks'])))
print('PHASE1=passed')
PY
)" || fail 'authenticated API round-trip through web/nginx failed'

document_id="$(printf '%s\n' "$phase1_output" | sed -n 's/^DOCUMENT_ID=//p')"
document_sha="$(printf '%s\n' "$phase1_output" | sed -n 's/^DOCUMENT_SHA256=//p')"
session_token="$(printf '%s\n' "$phase1_output" | sed -n 's/^TOKEN=//p')"
[ -n "$document_id" ] && [ -n "$document_sha" ] && [ -n "$session_token" ] \
  || fail 'phase 1 did not return the expected state'
printf '%s\n' "$phase1_output" | grep -q '^PHASE1=passed$' \
  || fail 'phase 1 did not report success'
log "authenticated round-trip passed for document $document_id"

# The published file on the persistent volume must be the exact original.
stored_sha="$(compose_exec business-api sha256sum "/data/documents/${document_id}.md" | awk '{print $1}')"
expect_equal "$stored_sha" "$document_sha" 'stored document bytes'

volume_owner_check() {
  local stage="$1" output
  output="$(compose_exec business-api sh -ec \
    'stat -c "%u:%g" /data /data/business.db "/data/documents/$1.md"' sh "$document_id")"
  expect_equal "$output" "$(printf '10001:10001\n10001:10001\n10001:10001')" \
    "$stage business_data ownership"
}
volume_owner_check 'initial'

# No plaintext credential may be persisted in the business volume.
reset_exec_env
set_exec_var SMOKE_ADMIN_PASSWORD "$admin_password"
set_exec_var LLM_API_KEY "$llm_api_key"
set_exec_var EMBEDDING_API_KEY "$embedding_api_key"
set_exec_var NEO4J_PASSWORD "$neo4j_password"
if compose_exec business-api sh -ec \
  'for name in SMOKE_ADMIN_PASSWORD LLM_API_KEY EMBEDDING_API_KEY NEO4J_PASSWORD; do
     value=$(printenv "$name")
     if [ -n "$value" ] && grep -R -F -q -- "$value" /data 2>/dev/null; then
       printf "plaintext %s found in business_data\n" "$name"
       exit 1
     fi
   done'; then
  :
else
  fail 'a plaintext credential was found in the persisted business volume'
fi

# --- Image/package inspection -------------------------------------------
# Both images are inspected: configuration, labels and layer history must not
# contain any synthetic credential.
for image in "$backend_image" "$frontend_image"; do
  image_env="$(docker_cmd docker image inspect --format '{{json .Config.Env}}' "$image")"
  image_labels="$(docker_cmd docker image inspect --format '{{json .Config.Labels}}' "$image")"
  image_history="$(docker_cmd docker history --no-trunc --format '{{.CreatedBy}}' "$image")"
  for secret in "$llm_api_key" "$embedding_api_key" "$neo4j_password" "$admin_password"; do
    case "$image_env$image_labels$image_history" in
      *"$secret"*) fail "a synthetic credential leaked into image configuration or history: $image" ;;
    esac
  done
done
backend_env="$(docker_cmd docker image inspect --format '{{json .Config.Env}}' "$backend_image")"
backend_labels="$(docker_cmd docker image inspect --format '{{json .Config.Labels}}' "$backend_image")"
case "$backend_env" in
  *"VCS_REF=$sha"*) ;;
  *) fail 'backend image does not record the tested revision as VCS_REF' ;;
esac
contains "$backend_labels" "\"org.opencontainers.image.revision\":\"$sha\"" \
  || fail 'backend image OCI revision label does not match the tested revision'
expect_equal "$(docker_cmd docker image inspect --format '{{.Config.User}}' "$backend_image")" app \
  'backend image default user'
expect_equal "$(docker_cmd docker image inspect --format '{{.Config.User}}' "$frontend_image")" 101 \
  'frontend image runs as the nginx-unprivileged user'

# Shared scan snippets for the image content checks. They run inside the image
# under `sh -e`, where `! cmd` is exempt from errexit, so every prohibited item
# is an explicit nonzero return instead. A synthetic canary proves each check
# can actually go red before the real scan runs.
image_check_lib="$(cat <<'SH'
scan_artifacts() {
  depth="$1"
  shift
  list="$(mktemp)" || return 2
  err="$(mktemp)" || return 2
  if ! find "$@" -maxdepth "$depth" \
    \( -path /proc -o -path /sys -o -path /dev -o -path /root \) -prune -o \
    \( -name '.env' -o -name '.env.*' -o -name '.llm_config*' -o -name 'business.db*' \) \
    -print >"$list" 2>"$err"; then
    echo "artifact scan failed under: $*" >&2
    cat "$err" >&2
    rm -f "$list" "$err"
    return 2
  fi
  if [ -s "$list" ]; then
    echo 'prohibited artifacts found:' >&2
    cat "$list" >&2
    rm -f "$list" "$err"
    return 1
  fi
  rm -f "$list" "$err"
}

require_absent() {
  if command -v "$1" >/dev/null 2>&1; then
    echo "prohibited tool present: $1" >&2
    return 1
  fi
}

canary_artifacts() {
  dir="$(mktemp -d)" || exit 1
  : >"$dir/.env"
  rc=0
  scan_artifacts 2 "$dir" || rc=$?
  rm -rf "$dir"
  [ "$rc" -eq 1 ] || { echo "artifact canary was not detected (rc=$rc)" >&2; exit 1; }
}

canary_tools() {
  dir="$(mktemp -d)" || exit 1
  printf '#!/bin/sh\nexit 0\n' >"$dir/pytest"
  chmod +x "$dir/pytest"
  rc=0
  (PATH="$dir:$PATH"; require_absent pytest) || rc=$?
  rm -rf "$dir"
  [ "$rc" -eq 1 ] || { echo "tool canary was not detected (rc=$rc)" >&2; exit 1; }
}

canary_artifacts
canary_tools
SH
)"

if ! {
  printf '%s\n' "$image_check_lib"
  cat <<'SH'
test ! -e /app/mcp_server
test ! -e /app/server/tests
test ! -e /app/tests
test ! -e /workspace
scan_artifacts 2 /app
require_absent pytest
require_absent ruff
require_absent pyright
test "$(id -u)" = 10001
SH
} | docker_cmd docker run --rm -i --network none --entrypoint sh "$backend_image" -e -s; then
  fail 'backend image content checks failed'
fi

if ! {
  printf '%s\n' "$image_check_lib"
  cat <<'SH'
test -f /usr/share/nginx/html/index.html
test ! -e /workspace
test ! -e /app
# /root is pruned by scan_artifacts: the runtime user cannot read it.
scan_artifacts 3 /
test "$(id -u)" = 101
SH
} | docker_cmd docker run --rm -i --network none --entrypoint sh "$frontend_image" -e -s; then
  fail 'frontend image content checks failed'
fi

# --- Recreate API/worker/web without bootstrap settings -------------------
log 'recreating API/worker/web without bootstrap settings'
grep -v '^BUSINESS_AUTH_BOOTSTRAP_' "$work/business.env" > "$work/business.env.recreated"
mv "$work/business.env.recreated" "$work/business.env"

if ! compose up -d --force-recreate --wait --wait-timeout "$wait_timeout" \
  business-api business-worker web > "$work/recreate.log" 2>&1; then
  cat "$work/recreate.log" >&2
  fail 'API/worker/web did not become healthy after recreation without bootstrap settings'
fi
for service in web business-api business-worker; do
  wait_healthy "$service"
done
api_env="$(docker_cmd docker inspect --format '{{json .Config.Env}}' "$(service_container business-api)")"
if contains "$api_env" "\"BUSINESS_AUTH_BOOTSTRAP_USERNAME=$admin_user\"" \
  || contains "$api_env" "\"BUSINESS_AUTH_BOOTSTRAP_PASSWORD=$admin_password\""; then
  fail 'bootstrap settings are still present after recreation'
fi

reset_exec_env
set_exec_var SMOKE_ADMIN_USER "$admin_user"
set_exec_var SMOKE_ADMIN_PASSWORD "$admin_password"
set_exec_var SMOKE_TOKEN "$session_token"
set_exec_var SMOKE_DOCUMENT_ID "$document_id"
set_exec_var SMOKE_DOCUMENT_SHA256 "$document_sha"

log 'checking the persisted session and business record after recreation'
phase2_output="$(run_in_api <<'PY'
import json
import os
from urllib import error, request

BASE = 'http://web:8080'


def fail(message):
    print('CHECK_FAILED=' + message)
    raise SystemExit(1)


def call(method, path, *, body=None, headers=None):
    req = request.Request(BASE + path, data=body, method=method, headers=headers or {})
    try:
        with request.urlopen(req, timeout=180) as response:
            return response.status, response.read()
    except error.HTTPError as exc:
        return exc.code, exc.read()


token = os.environ['SMOKE_TOKEN']
document_id = os.environ['SMOKE_DOCUMENT_ID']
expected_sha = os.environ['SMOKE_DOCUMENT_SHA256']

status, body = call(
    'GET', '/api/v1/documents/' + document_id, headers={'Authorization': 'Bearer ' + token}
)
if status != 200:
    fail(f'pre-recreation session could not read the document after recreation: {status}')
if json.loads(body)['file_sha256'] != expected_sha:
    fail('document changed across recreation')

status, _ = call('GET', '/api/v1/auth/sessions', headers={'Authorization': 'Bearer ' + token})
if status != 200:
    fail(f'pre-recreation session is not valid after recreation: {status}')

status, body = call(
    'POST',
    '/api/v1/auth/login',
    body=json.dumps(
        {
            'username': os.environ['SMOKE_ADMIN_USER'],
            'password': os.environ['SMOKE_ADMIN_PASSWORD'],
        }
    ).encode(),
    headers={'Content-Type': 'application/json'},
)
if status != 200:
    fail(f'login without bootstrap settings failed: {status}')

print('PHASE2=passed')
PY
)" || fail 'persisted session or business record check failed'
printf '%s\n' "$phase2_output" | grep -q '^PHASE2=passed$' \
  || fail 'phase 2 did not report success'
volume_owner_check 'post-recreation'
# The original bytes must still be byte-identical after recreation.
stored_sha="$(compose_exec business-api sha256sum "/data/documents/${document_id}.md" | awk '{print $1}')"
expect_equal "$stored_sha" "$document_sha" 'stored document bytes after recreation'
log 'session, business record and volume ownership survived recreation'

# --- Neo4j named-volume persistence --------------------------------------
neo4j_query() {
  compose_exec_plain neo4j sh -ec '
    set -eu
    umask 077
    cfg=$(mktemp /tmp/smoke-neo4j.XXXXXX)
    trap "rm -f \"$cfg\"" EXIT INT TERM HUP
    auth="${NEO4J_AUTH:?}"
    case "$auth" in */*) ;; *) exit 1 ;; esac
    user=${auth%%/*}
    pass=${auth#*/}
    token=$(printf "%s" "$user:$pass" | base64 | tr -d "\r\n")
    printf "header = Authorization: Basic %s\n" "$token" > "$cfg"
    payload=$(jq -cn --arg statement "$1" "{statements: [{statement: \$statement, resultDataContents: [\"row\"]}]}")
    wget --config="$cfg" -q --no-proxy --tries=1 --timeout=10 -O - \
      --header="Content-Type: application/json" --post-data="$payload" \
      http://localhost:7474/db/neo4j/tx/commit
  ' sh "$1"
}

log 'checking Neo4j named-volume persistence with one disposable marker'
neo4j_query "CREATE (m:BusinessTopologySmokeMarker {id: '$marker'}) RETURN m.id AS id" \
  | grep -Fq "$marker" || fail 'could not create the disposable Neo4j marker'
if ! compose up -d --force-recreate --wait --wait-timeout "$wait_timeout" neo4j \
  > "$work/neo4j-recreate.log" 2>&1; then
  cat "$work/neo4j-recreate.log" >&2
  fail 'Neo4j did not become healthy after container recreation'
fi
wait_healthy neo4j
neo4j_query "MATCH (m:BusinessTopologySmokeMarker {id: '$marker'}) RETURN count(m) AS count" \
  | grep -Eq '"row"[[:space:]]*:[[:space:]]*\[1\]' \
  || fail 'Neo4j marker did not survive container recreation on the named volume'
neo4j_query "MATCH (m:BusinessTopologySmokeMarker {id: '$marker'}) DELETE m" >/dev/null
log 'Neo4j marker survived container recreation'

# --- Scoped cleanup and leftover verification ---------------------------
log 'removing the disposable project'
compose down -v --timeout 20 > "$work/down.log" 2>&1 || {
  cat "$work/down.log" >&2
  fail 'could not remove the disposable Compose project'
}
docker_cmd docker image rm -f "$backend_image" "$frontend_image" >/dev/null 2>&1 || true

# Leftover checks fail on both a Docker listing error and any remaining
# resource; they only match this run's exact project label or image tags.
expect_no_leftovers() {
  local description="$1" output
  shift
  if ! output="$("$@" 2>&1)"; then
    fail "could not list $description: $output"
  fi
  [ -z "$output" ] || fail "$description remain: $output"
}
expect_no_leftovers 'containers from the smoke project' \
  docker_cmd docker ps -aq --filter "label=com.docker.compose.project=$project"
expect_no_leftovers 'volumes from the smoke project' \
  docker_cmd docker volume ls -q --filter "label=com.docker.compose.project=$project"
expect_no_leftovers 'networks from the smoke project' \
  docker_cmd docker network ls -q --filter "label=com.docker.compose.project=$project"
for ref in "$backend_image" "$frontend_image"; do
  expect_no_leftovers "per-run smoke image $ref" docker_cmd docker image ls -q "$ref"
done

finished_project="$project"
project=''
backend_image=''
frontend_image=''

log "production topology smoke passed: revision $sha (project $finished_project)"
log 'verified: exact-SHA image build, full Compose boot, health, isolation, config,'
log 'authenticated web/nginx round-trip, named-volume persistence across recreation,'
log 'non-root identities, image/topology hygiene and scoped cleanup'
