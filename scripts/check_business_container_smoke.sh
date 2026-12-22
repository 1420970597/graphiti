#!/usr/bin/env bash
set -euo pipefail

# Narrow, synthetic container smoke for the business stack:
#  - business/dev Compose image and Dockerfile base image references use
#    digests that resolve for amd64 and arm64;
#  - the pinned Neo4j image provides the tools its Compose healthcheck needs,
#    and that healthcheck turns healthy against a real, throwaway container;
#  - the pinned nginx image provides wget for the web healthcheck.
# It uses synthetic credentials, a project-local internal network, no published
# ports and an anonymous data volume. It never reads repository .env files.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

work="$(mktemp -d "${TMPDIR:-/tmp}/graphiti-business-container-smoke.XXXXXX")"
project="graphiti-business-container-smoke-$$"
chmod 700 "$work"

cat > "$work/business.env" <<'EOF'
# Synthetic values only; never deployment or development credentials.
LLM_API_KEY=ci-placeholder
NEO4J_USER=neo4j
NEO4J_PASSWORD=ci-placeholder-neo4j-password
EOF

cat > "$work/override.yml" <<'EOF'
services:
  neo4j:
    # Anonymous volume: ephemeral data, removed with the project.
    volumes: !override
      - /data
EOF

compose() {
  env -i PATH="$PATH" HOME="${HOME:-/tmp}" \
    docker compose -p "$project" --env-file "$work/business.env" \
    -f docker-compose.business.yml -f "$work/override.yml" "$@"
}

cleanup() {
  compose down -v --timeout 5 >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT INT TERM HUP

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

# --- Static pins -----------------------------------------------------------
for file in docker-compose.business.yml docker-compose.dev.yml; do
  while IFS= read -r ref; do
    case "$ref" in
      graphiti-business-*:local | *@sha256:*) ;;
      *) fail "unpinned image reference in $file: $ref" ;;
    esac
  done < <(sed -nE 's/^[[:space:]]+image:[[:space:]]+//p' "$file")
done

for file in Dockerfile.dev server/Dockerfile.business frontend/Dockerfile; do
  while IFS= read -r ref; do
    case "$ref" in
      *@sha256:*) ;;
      *) fail "unpinned FROM reference in $file: $ref" ;;
    esac
  done < <(sed -nE 's/^FROM[[:space:]]+([^[:space:]]+).*/\1/p' "$file")
done

# --- Fixed non-root business identity -------------------------------------
app_uid="$(sed -nE 's/.*useradd .*--uid ([0-9]+).*/\1/p' server/Dockerfile.business)"
app_gid="$(sed -nE 's/.*groupadd .*--gid ([0-9]+).*/\1/p' server/Dockerfile.business)"
[ -n "$app_uid" ] && [ -n "$app_gid" ] \
  || fail 'server/Dockerfile.business must declare an explicit app UID and GID'
[ "$app_uid" = "$app_gid" ] \
  || fail "business app UID ($app_uid) and GID ($app_gid) must be the same shared identity"
[ "$app_uid" -ne 0 ] || fail 'business app must not run as root'
if grep -vE '^[[:space:]]*#' server/Dockerfile.business | grep -qE 'useradd --system|groupadd --system'; then
  fail 'business app identity must not be allocated dynamically with --system'
fi
python_image="$(sed -nE 's/^FROM[[:space:]]+(python[^[:space:]]+).*/\1/p' server/Dockerfile.business | head -n1)"
[ -n "$python_image" ] || fail 'python base image not found in server/Dockerfile.business'
# Prove the exact identity commands work on the pinned base image, without a
# full backend image build and without network access.
docker run --rm --network none \
  --env "APP_UID=$app_uid" --env "APP_GID=$app_gid" \
  --entrypoint sh "$python_image" -ec '
    set -eu
    groupadd --gid "$APP_GID" app
    useradd --uid "$APP_UID" --gid app --no-create-home --home-dir /app --shell /usr/sbin/nologin app
    [ "$(id -u app)" = "$APP_UID" ]
    [ "$(id -g app)" = "$APP_GID" ]
  '

# --- Multi-arch manifests --------------------------------------------------
mapfile -t pinned_refs < <(
  {
    sed -nE 's/^[[:space:]]+image:[[:space:]]+//p' docker-compose.business.yml docker-compose.dev.yml
    sed -nE 's/^FROM[[:space:]]+([^[:space:]]+).*/\1/p' Dockerfile.dev server/Dockerfile.business frontend/Dockerfile
  } | grep '@sha256:' | sort -u
)
[ "${#pinned_refs[@]}" -gt 0 ] || fail 'no digest-pinned references found'
for ref in "${pinned_refs[@]}"; do
  manifest="$(docker buildx imagetools inspect "$ref")" \
    || fail "cannot resolve manifest for $ref"
  for platform in linux/amd64 linux/arm64; do
    grep -qE "Platform:[[:space:]]+$platform" <<<"$manifest" \
      || fail "missing $platform manifest for $ref"
  done
done

# --- Required healthcheck tools -------------------------------------------
compose config --format json > "$work/business.json"
neo4j_image="$(grep -oE '"image": "neo4j:[^"]+"' "$work/business.json" | head -n1 | sed -E 's/^"image": "(.*)"$/\1/')"
[ -n "$neo4j_image" ] || fail 'neo4j image not found in rendered business Compose config'
nginx_image="$(sed -nE 's/^FROM[[:space:]]+(nginx[^[:space:]]+).*/\1/p' frontend/Dockerfile | head -n1)"
[ -n "$nginx_image" ] || fail 'nginx image not found in frontend/Dockerfile'

docker run --rm --network none --entrypoint sh "$neo4j_image" -ec '
  for tool in wget jq base64 mktemp tr; do
    command -v "$tool" >/dev/null || { echo "neo4j image is missing $tool required by its healthcheck" >&2; exit 1; }
  done
'
docker run --rm --network none --entrypoint sh "$nginx_image" -ec '
  command -v wget >/dev/null || { echo "nginx image is missing wget required by the web healthcheck" >&2; exit 1; }
'

# --- Live Neo4j healthcheck ------------------------------------------------
if ! compose up -d --wait --wait-timeout 180 neo4j; then
  compose logs --no-color --tail 40 neo4j >&2 || true
  exit 1
fi
cid="$(compose ps -q neo4j)"
[ -n "$cid" ] || fail 'neo4j smoke container not found'
network="${project}_graph"
container_networks="$(docker inspect --format '{{range $name, $_ := .NetworkSettings.Networks}}{{println $name}}{{end}}' "$cid")"
[ "$container_networks" = "$network" ] || fail 'neo4j smoke container joined an unexpected network'
internal="$(docker network inspect --format '{{.Internal}}' "$network")"
[ "$internal" = true ] || fail 'neo4j smoke network must be internal'
status="$(docker inspect --format '{{.State.Health.Status}}' "$cid")"
[ "$status" = healthy ] || fail "neo4j health status is '$status', expected healthy"
if [ -n "$(docker port "$cid")" ]; then
  docker port "$cid" >&2
  fail 'neo4j smoke container unexpectedly publishes a port'
fi

printf 'business container smoke passed: digest pins, multi-arch manifests, fixed non-root identity, neo4j healthcheck, nginx wget\n'
