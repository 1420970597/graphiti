#!/usr/bin/env bash
# Run the synthetic cross-process business acceptance test (TODO 9.1/9.4) and
# its bounded metrics-artifact contract (TODO 9.5) in an isolated, disposable
# Docker Compose environment.
#
# What it owns and cleans up:
#   * one uniquely named Compose project (containers, Neo4j volume, test volume)
#   * one uniquely named internal bridge network with an explicitly chosen
#     private subnet, created because the Docker default address pool may be
#     exhausted
#   * one uniquely tagged application image and one retained artifact directory
#
# It never touches other Compose projects, containers, networks or volumes and
# never prunes or restarts Docker.
#
# Isolation properties:
#   * Docker/Compose run with a sterile client environment and no project
#     dotenv file, so the caller's shell, .env or .llm_config cannot change
#     what is started.
#   * The application image and Compose inputs come from the recorded commit. The
#     Compose app service mounts no host source tree, so the container sees
#     only the reviewed sources baked into the image.
#   * Neo4j runs on the internal network with no host port and one generated
#     test-only password. The API and worker listen only on loopback inside
#     the container; the only model endpoint is the deterministic local
#     fixture started by the test.
#   * Telemetry is disabled.
#
# Prerequisites: Docker and its Compose plugin. The first build pulls the
# pinned base images from Dockerfile.dev (needs package/image access); later
# runs reuse Docker's layer cache.
#
# Usage: scripts/run_business_cross_process_acceptance.sh

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

code_version="$(git rev-parse --verify HEAD)"
if ! git show "${code_version}:scripts/run_business_cross_process_acceptance.sh" \
  | cmp -s - "${repo_root}/scripts/${BASH_SOURCE[0]##*/}"; then
  echo 'commit the acceptance runner before running it' >&2
  exit 1
fi

docker_bin="$(command -v docker)"
run_id="$(date +%Y%m%d%H%M%S)-$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')"
project="graphiti-acceptance-${run_id}"
image="${project}:local"
network="${project}-net"
artifacts="${repo_root}/output/acceptance/${run_id}"
workdir="$(mktemp -d)"
network_created=false

# Sterile Docker CLI environment: no caller dotenv, shell settings or Docker
# credentials take part in this run.
docker_env=(env -i PATH="$PATH" HOME="${workdir}/home")
if [ -n "${DOCKER_HOST:-}" ]; then
  docker_env+=(DOCKER_HOST="$DOCKER_HOST")
fi
docker_cli() {
  "${docker_env[@]}" "$docker_bin" "$@"
}

compose() {
  docker_cli compose \
    --env-file /dev/null \
    -f "${workdir}/docker-compose.dev.yml" \
    -f "${workdir}/docker-compose.test.yml" \
    -f "${workdir}/network.yml" \
    -p "$project" \
    "$@"
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  local teardown_failed=false
  # Tear down only this run's project, network and temporary files. A failure
  # is reported and makes an otherwise green run fail: it must not return
  # success while resources remain.
  if [ -f "${workdir}/network.yml" ]; then
    # The graph database is in the integration profile, so down needs the same
    # profile or it would leave that container and volume behind.
    if ! compose --profile integration down -v --timeout 30 >/dev/null 2>"${workdir}/teardown.log"; then
      teardown_failed=true
      echo "acceptance teardown failed for project ${project}; resources may remain" >&2
      sed 's/^/  /' "${workdir}/teardown.log" >&2 || true
    fi
  fi
  if [ "$network_created" = true ] && docker_cli network inspect "$network" >/dev/null 2>&1; then
    if ! docker_cli network rm "$network" >/dev/null 2>&1; then
      teardown_failed=true
      echo "could not remove acceptance network ${network}" >&2
    fi
  fi
  if docker_cli image inspect "$image" >/dev/null 2>&1; then
    if ! docker_cli image rm --no-prune "$image" >/dev/null 2>&1; then
      teardown_failed=true
      echo "could not remove acceptance image ${image}" >&2
    fi
  fi
  rm -rf "$workdir"
  if [ -d "$artifacts" ] && [ -z "$(ls -A "$artifacts" 2>/dev/null)" ]; then
    rmdir "$artifacts" 2>/dev/null || true
  fi
  if [ "$teardown_failed" = true ] && [ "$status" -eq 0 ]; then
    status=1
  fi
  if [ "$status" -eq 0 ]; then
    echo "acceptance passed at ${code_version}"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$artifacts" "${workdir}/home"
git show "${code_version}:docker-compose.dev.yml" > "${workdir}/docker-compose.dev.yml"
git show "${code_version}:docker-compose.test.yml" > "${workdir}/docker-compose.test.yml"

# Allocate an explicitly subnetted internal network instead of pruning anyone
# else's networks. The loop is bounded and skips subnets the kernel or Docker
# already uses; a failure here leaves the trap to clean up.
subnet=''
attempts=0
max_attempts=64
for second in {250..255}; do
  for third in {0..255}; do
    if [ "$attempts" -ge "$max_attempts" ]; then
      break 2
    fi
    attempts=$((attempts + 1))
    candidate="10.${second}.${third}.0/24"
    if docker_cli network create --driver bridge --internal --subnet "$candidate" \
      "$network" >/dev/null 2>&1; then
      network_created=true
      subnet="$candidate"
      break 2
    fi
  done
done
if [ "$network_created" != true ]; then
  echo 'could not allocate an isolated private subnet for the acceptance network' >&2
  exit 1
fi
echo "acceptance network ${network} uses ${subnet}"

neo4j_password="$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"
cat > "${workdir}/network.yml" <<YAML
networks:
  default:
    external: true
    name: ${network}
services:
  app-dev:
    image: ${image}
    volumes: !override
      - app_test_data:/data
  neo4j:
    environment:
      NEO4J_AUTH: neo4j/${neo4j_password}
YAML

# Build the exact recorded commit into the disposable application image.
# Docker's layer cache keeps repeat runs cheap; no host source tree is mounted
# into the test container. Set DOCKER_BUILD_NETWORK=host only when the daemon's
# default bridge is unavailable for build steps; the acceptance runtime still
# uses its own internal network.
build_network_args=()
if [ -n "${DOCKER_BUILD_NETWORK:-}" ]; then
  build_network_args=(--network "$DOCKER_BUILD_NETWORK")
fi
echo "building ${image} from ${code_version}"
git archive "$code_version" | docker_cli build "${build_network_args[@]}" -f Dockerfile.dev -t "$image" -

# Start only the disposable graph database. docker-compose.test.yml removes its
# host port mappings, and the network override keeps it internal.
compose --profile integration up -d --wait --wait-timeout 180 neo4j

compose run --rm -T \
  -e BUSINESS_ACCEPTANCE_ISOLATED=1 \
  -e BUSINESS_ACCEPTANCE_ROOT=/artifacts \
  -e BUSINESS_CODE_VERSION="$code_version" \
  -e GRAPHITI_TELEMETRY_ENABLED=false \
  -e NEO4J_URI=bolt://neo4j:7687 \
  -e NEO4J_USER=neo4j \
  -e NEO4J_PASSWORD="$neo4j_password" \
  -v "${artifacts}:/artifacts" \
  app-dev \
  bash -c 'cd /workspace/server && PYTHONPATH=/workspace:/workspace/server /opt/server-venv/bin/python -m pytest tests/test_acceptance_metrics_contract.py tests/test_business_cross_process_acceptance.py -q -p no:cacheprovider'
