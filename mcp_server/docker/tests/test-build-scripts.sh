#!/usr/bin/env bash
# Behavioral tests for the MCP Docker build scripts.
#
# Docker and curl are stubbed: nothing is built, pushed, or fetched. The
# scripts are exercised from the repository root, from their own directory,
# and from an unrelated directory, plus against small fake project trees for
# version resolution and failure cases.
#
# Run from the mounted repository root in a development container with Bash
# and Python 3.11 or newer: bash mcp_server/docker/tests/test-build-scripts.sh

set -u
unset CDPATH

TESTS_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 1
DOCKER_DIR=$(cd -- "${TESTS_DIR}/.." && pwd) || exit 1
REPO_ROOT=$(cd -- "${DOCKER_DIR}/../.." && pwd) || exit 1

CHECKS=0
FAILURES=0
TMP=$(cd -- "${TMPDIR:-/tmp}" && mktemp -d -- "$(pwd -P)/graphiti-mcp-build.XXXXXXXX") || exit 1
trap 'rm -rf "$TMP"' EXIT

pass() {
  CHECKS=$((CHECKS + 1))
  printf 'ok %d - %s\n' "$CHECKS" "$1"
}

fail() {
  CHECKS=$((CHECKS + 1))
  FAILURES=$((FAILURES + 1))
  printf 'not ok %d - %s\n' "$CHECKS" "$1"
}

check_contains() { # haystack needle label
  if [[ "$1" == *"$2"* ]]; then
    pass "$3"
  else
    fail "$3 (missing: $2)"
  fi
}

check_not_contains() { # haystack needle label
  if [[ "$1" != *"$2"* ]]; then
    pass "$3"
  else
    fail "$3 (unexpected: $2)"
  fi
}

check_eq() { # expected actual label
  if [ "$1" = "$2" ]; then
    pass "$3"
  else
    fail "$3 (expected '$1', got '$2')"
  fi
}

check_status() { # expected actual label
  if [ "$1" -eq "$2" ]; then
    pass "$3"
  else
    fail "$3 (expected exit $1, got $2; stderr: $(tr '\n' ' ' < "$TMP/err"))"
  fi
}

# --- docker and curl stubs -------------------------------------------------

STUB_BIN="$TMP/bin"
STUB_DOCKER_LOG="$TMP/docker.log"
STUB_CURL_LOG="$TMP/curl.log"
mkdir -p "$STUB_BIN" || exit 1

cat > "$STUB_BIN/docker" <<'STUB' || exit 1
#!/usr/bin/env bash
{
  printf 'cwd=%s' "$PWD"
  printf ' arg=%q' "$@"
  printf '\n'
} >> "$STUB_DOCKER_LOG"
exit "${STUB_DOCKER_EXIT:-0}"
STUB

cat > "$STUB_BIN/curl" <<'STUB' || exit 1
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_CURL_LOG"
if [ -n "${STUB_CURL_BODY:-}" ]; then
  printf '%s' "$STUB_CURL_BODY"
fi
exit "${STUB_CURL_EXIT:-0}"
STUB

chmod +x "$STUB_BIN/docker" "$STUB_BIN/curl" || exit 1
export PATH="$STUB_BIN:$PATH"
export STUB_DOCKER_LOG STUB_CURL_LOG

reset_stubs() {
  rm -f "$STUB_DOCKER_LOG" "$STUB_CURL_LOG"
  unset STUB_CURL_BODY STUB_CURL_EXIT STUB_DOCKER_EXIT
}

docker_log() { cat "$STUB_DOCKER_LOG" 2>/dev/null || true; }
curl_log() { cat "$STUB_CURL_LOG" 2>/dev/null || true; }
curl_called() { [ -s "$STUB_CURL_LOG" ]; }

run_script() { # script cwd [env assignments...]
  local script=$1 cwd=$2
  shift 2
  if [ "$#" -gt 0 ]; then
    ( cd "$cwd" && env "$@" "$script" ) > "$TMP/out" 2> "$TMP/err"
  else
    ( cd "$cwd" && "$script" ) > "$TMP/out" 2> "$TMP/err"
  fi
  RUN_STATUS=$?
  RUN_STDOUT=$(cat "$TMP/out")
  RUN_STDERR=$(cat "$TMP/err")
}

# --- fixtures --------------------------------------------------------------

new_fake_project() { # directory
  mkdir -p "$1/docker"
  cp "$DOCKER_DIR/build-with-version.sh" "$DOCKER_DIR/build-standalone.sh" "$1/docker/"

  cat > "$1/pyproject.toml" <<'EOF'
[project]
name = "mcp-server"
version = "9.8.7"
EOF

  cat > "$1/uv.lock" <<'EOF'
version = 1

[[package]]
name = "decoy"
version = "111.222.333"

[[package]]
name = "graphiti-core"
version = "6.5.4"
source = { registry = "https://pypi.org/simple" }

[package.optional-dependencies]
falkordb = [{ name = "falkordb" }]

[[package]]
name = "mcp-server"
version = "9.8.7"
dependencies = [{ name = "graphiti-core" }]

[package.metadata]
requires-dist = [{ name = "graphiti-core", extra = ["falkordb"], specifier = ">=0.32.0" }]
EOF
}

# --- same Docker argv from every working directory --------------------------

real_tree_case() { # script
  local script=$1 cwd log normalized
  local logs=()

  for cwd in "$REPO_ROOT" "$DOCKER_DIR" "$TMP"; do
    reset_stubs
    run_script "$DOCKER_DIR/$script" "$cwd"
    check_status 0 "$RUN_STATUS" "$script from $cwd exits 0"
    if curl_called; then
      fail "$script from $cwd must not query PyPI without opt-in"
    else
      pass "$script from $cwd does not query PyPI by default"
    fi
    log=$(docker_log)
    check_contains "$log" "cwd=$DOCKER_DIR " \
      "$script from $cwd runs docker in the script directory"
    check_contains "$log" "arg=.." \
      "$script from $cwd passes mcp_server as the build context"
    normalized=$(printf '%s\n' "$log" | sed -E 's/BUILD_DATE=[^ ]+/BUILD_DATE=<normalized>/')
    logs+=("$normalized")
  done

  check_eq "${logs[0]}" "${logs[1]}" \
    "$script produces identical Docker argv from repo root and script dir"
  check_eq "${logs[0]}" "${logs[2]}" \
    "$script produces identical Docker argv from an unrelated directory"

  reset_stubs
  run_script "mcp_server/docker/$script" "$REPO_ROOT" "CDPATH=."
  check_status 0 "$RUN_STATUS" "$script accepts a relative path with CDPATH set"
}

# --- versions come from the fake project's pyproject.toml and uv.lock -------

fake_tree_case() { # script
  local script=$1 fake=$TMP/fake log
  reset_stubs
  run_script "$fake/docker/$script" "$REPO_ROOT"
  check_status 0 "$RUN_STATUS" "$script resolves versions from the fake project"
  log=$(docker_log)

  check_eq 1 "$(printf '%s\n' "$log" | grep -c '^cwd=' || true)" \
    "$script invokes docker exactly once"
  check_contains "$log" "arg=MCP_SERVER_VERSION=9.8.7" \
    "$script reads [project].version from the MCP pyproject.toml"
  check_contains "$log" "arg=GRAPHITI_CORE_VERSION=6.5.4" \
    "$script reads the resolved graphiti-core version from uv.lock"
  check_not_contains "$log" "111.222.333" \
    "$script ignores versions of other locked packages"

  if [ "$script" = "build-standalone.sh" ]; then
    check_contains "$log" "arg=-f arg=Dockerfile.standalone arg=-t" \
      "$script builds Dockerfile.standalone"
    check_contains "$log" "arg=zepai/knowledge-graph-mcp:9.8.7-graphiti-6.5.4-standalone" \
      "$script tags the standalone image with both versions"
  else
    check_contains "$log" "arg=-f arg=Dockerfile arg=-t" \
      "$script builds Dockerfile"
    check_contains "$log" "arg=zepai/knowledge-graph-mcp:9.8.7-graphiti-6.5.4" \
      "$script tags the image with both versions"
  fi
}

# --- failure cases ---------------------------------------------------------

expect_failure() { # script fake label expected_stderr [env assignments...]
  local script=$1 fake=$2 label=$3 expected=$4
  shift 4
  reset_stubs
  run_script "$fake/docker/$script" "$REPO_ROOT" "$@"
  if [ "$RUN_STATUS" -ne 0 ]; then
    pass "$label fails"
  else
    fail "$label should fail"
  fi
  check_contains "$RUN_STDERR" "$expected" "$label reports a clear error"
  if [ -e "$STUB_DOCKER_LOG" ]; then
    fail "$label must not invoke docker"
  else
    pass "$label does not invoke docker"
  fi
}

# Metadata-only mention of graphiti-core is not a resolved package entry.
fake=$TMP/metadata-only
new_fake_project "$fake"
cat > "$fake/uv.lock" <<'EOF'
version = 1

[[package]]
name = "mcp-server"
version = "9.8.7"

[package.metadata]
requires-dist = [{ name = "graphiti-core", specifier = ">=0.32.0" }]
EOF
expect_failure build-with-version.sh "$fake" "metadata-only graphiti-core" \
  "no direct graphiti-core"

# Two direct graphiti-core entries are ambiguous.
fake=$TMP/ambiguous
new_fake_project "$fake"
cat >> "$fake/uv.lock" <<'EOF'

[[package]]
name = "graphiti-core"
version = "6.5.5"
EOF
expect_failure build-with-version.sh "$fake" "ambiguous graphiti-core" \
  "ambiguous graphiti-core versions"

# A pyproject without [project].version fails early.
fake=$TMP/no-mcp-version
new_fake_project "$fake"
cat > "$fake/pyproject.toml" <<'EOF'
[project]
name = "mcp-server"
EOF
expect_failure build-with-version.sh "$fake" "missing MCP version" \
  "missing [project].version"

# A missing lock file fails early.
fake=$TMP/no-lock
new_fake_project "$fake"
rm -f "$fake/uv.lock"
expect_failure build-standalone.sh "$fake" "missing uv.lock" \
  "cannot read"

# An invalid explicit version is rejected before docker runs.
fake=$TMP/invalid-version
new_fake_project "$fake"
expect_failure build-with-version.sh "$fake" "invalid core version" \
  "not valid in a Docker tag" "GRAPHITI_CORE_VERSION=bad/version"

# Each script keeps its own copy of the resolution logic, so exercise both.
for script in build-with-version.sh build-standalone.sh; do
  # Explicit overrides win and do not need uv.lock.
  fake=$TMP/overrides-$script
  new_fake_project "$fake"
  rm -f "$fake/uv.lock"
  reset_stubs
  run_script "$fake/docker/$script" "$REPO_ROOT" \
    "MCP_SERVER_VERSION=4.5.6" "GRAPHITI_CORE_VERSION=1.2.3"
  check_status 0 "$RUN_STATUS" "$script: explicit overrides do not require uv.lock"
  log=$(docker_log)
  check_contains "$log" "arg=MCP_SERVER_VERSION=4.5.6" \
    "$script: MCP_SERVER_VERSION override is used"
  check_contains "$log" "arg=GRAPHITI_CORE_VERSION=1.2.3" \
    "$script: GRAPHITI_CORE_VERSION override is used"
  if curl_called; then
    fail "$script: explicit overrides must not query PyPI"
  else
    pass "$script: explicit overrides do not query PyPI"
  fi

  # Explicit PyPI opt-in succeeds with a stubbed response.
  fake=$TMP/pypi-success-$script
  new_fake_project "$fake"
  reset_stubs
  run_script "$fake/docker/$script" "$REPO_ROOT" \
    "GRAPHITI_CORE_USE_LATEST=1" 'STUB_CURL_BODY={"info":{"version":"9.9.9"}}'
  check_status 0 "$RUN_STATUS" "$script: PyPI opt-in succeeds with a stubbed response"
  log=$(docker_log)
  check_contains "$log" "arg=GRAPHITI_CORE_VERSION=9.9.9" \
    "$script: PyPI opt-in uses the queried version"
  check_contains "$(curl_log)" "-fsSL https://pypi.org/pypi/graphiti-core/json" \
    "$script: PyPI opt-in queries the graphiti-core JSON endpoint"

  # An explicit PyPI opt-in that cannot reach PyPI fails clearly.
  fake=$TMP/pypi-failure-$script
  new_fake_project "$fake"
  expect_failure "$script" "$fake" "$script: failed PyPI lookup" \
    "failed to resolve the latest graphiti-core version from PyPI" \
    "GRAPHITI_CORE_USE_LATEST=1" "STUB_CURL_EXIT=22" \
    'STUB_CURL_BODY={"info":{"version":"9.9.9"}}'
  expect_failure "$script" "$fake" "$script: null PyPI version" \
    "failed to resolve the latest graphiti-core version from PyPI" \
    "GRAPHITI_CORE_USE_LATEST=1" 'STUB_CURL_BODY={"info":{"version":null}}'
  check_contains "$(curl_log)" "-fsSL https://pypi.org/pypi/graphiti-core/json" \
    "$script: PyPI opt-in uses curl -fsSL"

  # Conflicting explicit version and PyPI opt-in fail before any lookup.
  fake=$TMP/conflicting-$script
  new_fake_project "$fake"
  expect_failure "$script" "$fake" "$script: conflicting core version options" \
    "set only one of GRAPHITI_CORE_VERSION and GRAPHITI_CORE_USE_LATEST" \
    "GRAPHITI_CORE_VERSION=1.2.3" "GRAPHITI_CORE_USE_LATEST=1"
  if curl_called; then
    fail "$script: conflicting options must not query PyPI"
  else
    pass "$script: conflicting options do not query PyPI"
  fi
done

# --- version and image-name consistency ------------------------------------

REPO_VERSION=$(python3 - "$REPO_ROOT/mcp_server/pyproject.toml" <<'PY'
import sys
import tomllib

with open(sys.argv[1], "rb") as fh:
    print(tomllib.load(fh)["project"]["version"])
PY
)

for dockerfile in Dockerfile Dockerfile.standalone; do
  check_contains "$(cat "$DOCKER_DIR/$dockerfile")" "ARG MCP_SERVER_VERSION=${REPO_VERSION}" \
    "$dockerfile default MCP_SERVER_VERSION matches mcp_server/pyproject.toml"
done
check_contains "$(cat "$DOCKER_DIR/docker-compose.yml")" \
  "MCP_SERVER_VERSION: \${MCP_SERVER_VERSION:-${REPO_VERSION}}" \
  "docker-compose.yml default MCP_SERVER_VERSION matches mcp_server/pyproject.toml"

for file in \
  build-with-version.sh \
  build-standalone.sh \
  github-actions-example.yml \
  docker-compose.yml \
  docker-compose-falkordb.yml \
  docker-compose-neo4j.yml \
  README-falkordb-combined.md; do
  content=$(cat "$DOCKER_DIR/$file")
  check_contains "$content" "zepai/knowledge-graph-mcp" \
    "$file uses the canonical MCP image repository"
  check_not_contains "$content" "zepai/graphiti-mcp" \
    "$file has no legacy graphiti-mcp image name"
  check_not_contains "$content" "zepai/graphiti-falkordb" \
    "$file has no legacy graphiti-falkordb image name"
done

MCP_README="$REPO_ROOT/mcp_server/README.md"
check_contains "$(cat "$MCP_README")" "zepai/knowledge-graph-mcp" \
  "mcp_server/README.md uses the canonical MCP image repository"

# --- run everything --------------------------------------------------------

real_tree_case build-with-version.sh
real_tree_case build-standalone.sh
new_fake_project "$TMP/fake"
fake_tree_case build-with-version.sh
fake_tree_case build-standalone.sh

echo ""
if [ "$FAILURES" -ne 0 ]; then
  echo "$FAILURES of $CHECKS checks failed"
  exit 1
fi
echo "All $CHECKS checks passed"
