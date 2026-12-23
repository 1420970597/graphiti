#!/usr/bin/env bash
set -euo pipefail

# Validate the optional BUSINESS_TRUSTED_PROXIES_FILE before `docker compose up`.
#
# docker-compose.business.yml mounts this host path read-only over the web
# container's inert nginx snippet. A missing path used to let Docker create a
# same-named directory, so nginx failed to include it and the web container
# restarted without naming the env mistake. Compose now refuses to create the
# path; this check additionally rejects a relative path, a directory, and an
# unreadable file with an actionable message.
#
# Usage:
#   BUSINESS_TRUSTED_PROXIES_FILE=/absolute/path bash scripts/check_business_trusted_proxies.sh
#   bash scripts/check_business_trusted_proxies.sh /absolute/path
# Unset or empty is valid: the tracked inert snippet is mounted instead.

value="${BUSINESS_TRUSTED_PROXIES_FILE:-}"
if [ "$#" -gt 0 ]; then
  value="$1"
fi

if [ -z "$value" ]; then
  printf 'BUSINESS_TRUSTED_PROXIES_FILE is unset or empty; using the inert tracked snippet.\n'
  exit 0
fi

case "$value" in
  /*) ;;
  *)
    printf 'BUSINESS_TRUSTED_PROXIES_FILE must be an absolute host path, got: %s\n' "$value" >&2
    printf 'Compose resolves a relative path against the Compose project directory, not the current shell.\n' >&2
    exit 1
    ;;
esac

if [ ! -e "$value" ]; then
  printf 'BUSINESS_TRUSTED_PROXIES_FILE does not exist: %s\n' "$value" >&2
  printf 'Create the nginx snippet first, or unset the variable to use the inert tracked default.\n' >&2
  exit 1
fi

if [ ! -f "$value" ]; then
  printf 'BUSINESS_TRUSTED_PROXIES_FILE must be a regular file, got: %s\n' "$value" >&2
  printf 'A directory here hides the snippet and makes nginx fail to include it.\n' >&2
  exit 1
fi

if [ ! -r "$value" ]; then
  printf 'BUSINESS_TRUSTED_PROXIES_FILE is not readable: %s\n' "$value" >&2
  exit 1
fi

printf 'BUSINESS_TRUSTED_PROXIES_FILE is a readable regular file: %s\n' "$value"
