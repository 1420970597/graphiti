#!/usr/bin/env bash
# Run the synthetic cross-process business acceptance test (TODO 9.1/9.4) in
# an isolated, disposable Docker Compose environment.
#
# What it owns and cleans up:
#   * one uniquely named Compose project (containers, Neo4j volume, test volume)
#   * one uniquely named bridge network with an explicitly chosen private
#     subnet, created because the Docker default address pool may be exhausted
#   * one host artifact directory under output/acceptance/<run-id>
#
# It never touches other Compose projects, containers, networks or volumes.
# Neo4j publishes no host port, the API and worker listen only on loopback
# inside the development container, and the only model endpoint is the
# deterministic local fixture started by the test. Telemetry is disabled.
#
# Prerequisites: Docker, the pinned Neo4j image, and the development image
# dependencies. The first run builds graphiti-acceptance-app-dev:local from
# Dockerfile.dev (needs package access); later runs reuse it. Rebuild after
# dependency changes:
#
#   docker compose -f docker-compose.dev.yml build app-dev
#
# Usage: scripts/run_business_cross_process_acceptance.sh

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

run_id="$(date +%Y%m%d%H%M%S)-$$"
project="graphiti-acceptance-${run_id}"
network="${project}-net"
artifacts="${repo_root}/output/acceptance/${run_id}"
workdir="$(mktemp -d)"
mkdir -p "$artifacts"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  # Tear down only this run's project, network and temporary files.
  docker compose \
    -f docker-compose.dev.yml \
    -f docker-compose.test.yml \
    -f "${workdir}/network.yml" \
    -p "$project" --profile integration down -v --remove-orphans >/dev/null 2>&1 || true
  docker network rm "$network" >/dev/null 2>&1 || true
  rm -rf "$workdir"
  if [ -d "$artifacts" ] && [ -z "$(ls -A "$artifacts" 2>/dev/null)" ]; then
    rmdir "$artifacts" 2>/dev/null || true
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

# The default Docker address pool can be exhausted on a busy host. Allocate an
# explicitly subnetted network instead of pruning anyone else's networks. The
# loop skips subnets the kernel or Docker already uses.
network_created=false
for second in $(seq 250 255); do
  for third in $(seq 0 255); do
    subnet="10.${second}.${third}.0/24"
    # --internal: the services have no route to the internet; the only model
    # endpoint is the loopback fixture inside the test process.
    if docker network create --driver bridge --internal --subnet "$subnet" "$network" >/dev/null 2>&1; then
      network_created=true
      break 2
    fi
  done
done
if [ "$network_created" != true ]; then
  echo 'could not allocate an isolated private subnet for the acceptance network' >&2
  exit 1
fi

cat > "${workdir}/network.yml" <<YAML
networks:
  default:
    external: true
    name: ${network}
services:
  app-dev:
    image: graphiti-acceptance-app-dev:local
YAML

compose=(
  docker compose
  -f docker-compose.dev.yml
  -f docker-compose.test.yml
  -f "${workdir}/network.yml"
  -p "$project"
)

# Start only the disposable graph database; docker-compose.test.yml removes its
# host port mappings and uses a project-scoped volume.
"${compose[@]}" --profile integration up -d --wait --wait-timeout 180 neo4j

code_version="$(git rev-parse HEAD)"
"${compose[@]}" run --rm -T \
  -v "${artifacts}:/artifacts" \
  -e BUSINESS_ACCEPTANCE_ROOT=/artifacts \
  -e BUSINESS_CODE_VERSION="$code_version" \
  -e GRAPHITI_TELEMETRY_ENABLED=false \
  app-dev \
  bash -lc 'cd /workspace/server && PYTHONPATH=/workspace:/workspace/server /opt/server-venv/bin/python -m pytest tests/test_business_cross_process_acceptance.py -q -p no:cacheprovider'

echo "acceptance passed at ${code_version}"
