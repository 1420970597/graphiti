#!/bin/bash
# Script to build and push standalone Docker image with both Neo4j and FalkorDB drivers
#
# Can be run from any directory: paths are anchored to this script.
#
# Version resolution:
#   MCP_SERVER_VERSION         Explicit MCP server version override
#                              (default: [project].version in mcp_server/pyproject.toml)
#   GRAPHITI_CORE_VERSION      Explicit graphiti-core version override
#                              (default: resolved graphiti-core version in mcp_server/uv.lock)
#   GRAPHITI_CORE_USE_LATEST=1  Resolve the latest graphiti-core version from PyPI
#                              instead of uv.lock (mutually exclusive with
#                              GRAPHITI_CORE_VERSION)

set -euo pipefail
unset CDPATH

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "${SCRIPT_DIR}/.." && pwd)

cd "${SCRIPT_DIR}"

die() {
  echo "Error: $*" >&2
  exit 1
}

read_mcp_version() {
  python3 - "${PROJECT_DIR}/pyproject.toml" <<'PY'
import sys

try:
    import tomllib
except ModuleNotFoundError:
    sys.exit("Error: python3 3.11 or newer is required to read TOML")

path = sys.argv[1]
try:
    with open(path, "rb") as fh:
        project = tomllib.load(fh).get("project", {})
except OSError as exc:
    sys.exit(f"Error: cannot read {path}: {exc}")
except tomllib.TOMLDecodeError as exc:
    sys.exit(f"Error: invalid TOML in {path}: {exc}")

version = project.get("version")
if not isinstance(version, str) or not version.strip():
    sys.exit(f"Error: missing [project].version in {path}")
print(version)
PY
}

read_locked_graphiti_core_version() {
  python3 - "${PROJECT_DIR}/uv.lock" <<'PY'
import sys

try:
    import tomllib
except ModuleNotFoundError:
    sys.exit("Error: python3 3.11 or newer is required to read TOML")

path = sys.argv[1]
try:
    with open(path, "rb") as fh:
        packages = tomllib.load(fh).get("package", [])
except OSError as exc:
    sys.exit(f"Error: cannot read {path}: {exc}")
except tomllib.TOMLDecodeError as exc:
    sys.exit(f"Error: invalid TOML in {path}: {exc}")

# Only top-level [[package]] entries are resolved packages; dependency
# metadata such as [package.metadata] requires-dist also names graphiti-core.
versions = sorted(
    {package["version"] for package in packages
     if package.get("name") == "graphiti-core" and package.get("version")}
)
if not versions:
    sys.exit(f"Error: no direct graphiti-core [[package]] entry with a version in {path}")
if len(versions) > 1:
    sys.exit(f"Error: ambiguous graphiti-core versions in {path}: {', '.join(versions)}")
print(versions[0])
PY
}

validate_version() {
  local version=$1 label=$2
  [ -n "${version}" ] || die "${label} version is empty"
  case "${version}" in
    *[[:space:]/:]*)
      die "${label} version '${version}' contains characters that are not valid in a Docker tag"
      ;;
  esac
}

if [ -n "${MCP_SERVER_VERSION:-}" ]; then
  MCP_VERSION=${MCP_SERVER_VERSION}
else
  command -v python3 >/dev/null 2>&1 || die "python3 is required to read [project].version"
  MCP_VERSION=$(read_mcp_version) || die "could not read [project].version from ${PROJECT_DIR}/pyproject.toml"
fi

if [ "${GRAPHITI_CORE_USE_LATEST:-0}" = "1" ]; then
  [ -z "${GRAPHITI_CORE_VERSION:-}" ] \
    || die "set only one of GRAPHITI_CORE_VERSION and GRAPHITI_CORE_USE_LATEST"
  command -v curl >/dev/null 2>&1 || die "curl is required for GRAPHITI_CORE_USE_LATEST=1"
  echo "Querying PyPI for the latest graphiti-core version..."
  GRAPHITI_CORE_VERSION=$(
    curl -fsSL https://pypi.org/pypi/graphiti-core/json |
      python3 -c '
import json
import sys

version = json.load(sys.stdin)["info"]["version"]
if not isinstance(version, str) or not version.strip():
    sys.exit("PyPI response did not contain a version string")
print(version)'
  ) || die "failed to resolve the latest graphiti-core version from PyPI"
elif [ -n "${GRAPHITI_CORE_VERSION:-}" ]; then
  : # explicit override
else
  command -v python3 >/dev/null 2>&1 || die "python3 is required to read uv.lock"
  GRAPHITI_CORE_VERSION=$(read_locked_graphiti_core_version) \
    || die "could not read the resolved graphiti-core version from ${PROJECT_DIR}/uv.lock"
fi

validate_version "${MCP_VERSION}" "MCP server"
validate_version "${GRAPHITI_CORE_VERSION}" "graphiti-core"

BUILD_DATE=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
VCS_REF=$(git -C "${PROJECT_DIR}" rev-parse --short HEAD 2>/dev/null || echo "unknown")

echo "Building standalone Docker image..."
docker build \
  --build-arg MCP_SERVER_VERSION="${MCP_VERSION}" \
  --build-arg GRAPHITI_CORE_VERSION="${GRAPHITI_CORE_VERSION}" \
  --build-arg BUILD_DATE="${BUILD_DATE}" \
  --build-arg VCS_REF="${VCS_REF}" \
  -f Dockerfile.standalone \
  -t "zepai/knowledge-graph-mcp:standalone" \
  -t "zepai/knowledge-graph-mcp:${MCP_VERSION}-standalone" \
  -t "zepai/knowledge-graph-mcp:${MCP_VERSION}-graphiti-${GRAPHITI_CORE_VERSION}-standalone" \
  ..

echo ""
echo "Build complete!"
echo "  MCP Server Version: ${MCP_VERSION}"
echo "  Graphiti Core Version: ${GRAPHITI_CORE_VERSION}"
echo "  Build Date: ${BUILD_DATE}"
echo "  VCS Ref: ${VCS_REF}"
echo ""
echo "Image tags:"
echo "  - zepai/knowledge-graph-mcp:standalone"
echo "  - zepai/knowledge-graph-mcp:${MCP_VERSION}-standalone"
echo "  - zepai/knowledge-graph-mcp:${MCP_VERSION}-graphiti-${GRAPHITI_CORE_VERSION}-standalone"
echo ""
echo "To push to DockerHub:"
echo "  docker push zepai/knowledge-graph-mcp:standalone"
echo "  docker push zepai/knowledge-graph-mcp:${MCP_VERSION}-standalone"
echo "  docker push zepai/knowledge-graph-mcp:${MCP_VERSION}-graphiti-${GRAPHITI_CORE_VERSION}-standalone"
echo ""
echo "Or push all tags:"
echo "  docker push --all-tags zepai/knowledge-graph-mcp"
