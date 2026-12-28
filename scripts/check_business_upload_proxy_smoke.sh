#!/usr/bin/env bash
set -euo pipefail

# Validate the document upload proxy contract of frontend/nginx.conf without
# any real document, service, credential, or published port:
#  - the real configuration passes `nginx -t` in the pinned web image;
#  - a scaled copy (2 MiB other routes, 3 MiB upload route) admits a whole
#    multipart request whose file part is at the per-file cap;
#  - the upload route rejects one byte above its cap with 413 before reaching
#    the upstream, and other routes keep the lower cap;
#  - fixed-length and chunked upload bodies both stream to the upstream.
# The upstream and client run in a container sharing the web container's
# loopback namespace on a `none` network. Writable nginx paths are tmpfs mounts
# so the smoke also works on hosts with a full or read-only container layer.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

work="$(mktemp -d "${TMPDIR:-/tmp}/graphiti-upload-proxy-smoke.XXXXXX")"
chmod 700 "$work"
nginx_name="graphiti-upload-proxy-smoke-nginx-$$"

nginx_image="$(sed -nE 's/^FROM[[:space:]]+(nginx[^[:space:]]+).*/\1/p' frontend/Dockerfile | head -n1)"
[ -n "$nginx_image" ] || { echo 'nginx image not found in frontend/Dockerfile' >&2; exit 1; }
client_image="${BUSINESS_UPLOAD_SMOKE_CLIENT_IMAGE:-$(sed -nE 's/^FROM[[:space:]]+(python[^[:space:]]+).*/\1/p' server/Dockerfile.business | head -n1)}"
[ -n "$client_image" ] || { echo 'client image not specified' >&2; exit 1; }

cleanup() {
  docker rm -f "$nginx_name" >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT INT TERM HUP

# --- Real configuration syntax -------------------------------------------
docker run --rm --network none \
  --add-host business-api:127.0.0.1 \
  --tmpfs /tmp:rw,size=64m,mode=1777 \
  --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
  --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
  -v "$repo_root/frontend/nginx.conf:/etc/nginx/conf.d/default.conf:ro" \
  -v "$repo_root/frontend/security-headers.conf:/etc/nginx/snippets/security-headers.conf:ro" \
  -v "$repo_root/frontend/trusted-proxies.conf:/etc/nginx/snippets/trusted-proxies.conf:ro" \
  --entrypoint nginx "$nginx_image" -t

# --- Scaled fixture ------------------------------------------------------
# Keep the same locations and 1 MiB headroom with a smaller file-size fixture.
grep -q 'client_max_body_size 512m;' frontend/nginx.conf \
  || { echo 'expected the server-level 512m cap in frontend/nginx.conf' >&2; exit 1; }
grep -q 'client_max_body_size 513m;' frontend/nginx.conf \
  || { echo 'expected the upload-route 513m cap in frontend/nginx.conf' >&2; exit 1; }
sed \
  -e 's#http://business-api:8000#http://127.0.0.1:9000#g' \
  -e 's/client_max_body_size 512m;/client_max_body_size 2m;/' \
  -e 's/client_max_body_size 513m;/client_max_body_size 3m;/' \
  frontend/nginx.conf > "$work/nginx.conf"

docker run -d --rm --name "$nginx_name" --network none \
  --tmpfs /tmp:rw,size=64m,mode=1777 \
  --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
  --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
  -v "$work/nginx.conf:/etc/nginx/conf.d/default.conf:ro" \
  -v "$repo_root/frontend/security-headers.conf:/etc/nginx/snippets/security-headers.conf:ro" \
  -v "$repo_root/frontend/trusted-proxies.conf:/etc/nginx/snippets/trusted-proxies.conf:ro" \
  --entrypoint nginx "$nginx_image" -g 'daemon off;' >/dev/null

for _ in $(seq 1 50); do
  docker exec "$nginx_name" wget -q -O /dev/null --timeout=1 http://127.0.0.1:8080/index.html \
    && break
  sleep 0.1
done

# --- Synthetic HTTP behavior --------------------------------------------
docker run --rm \
  --network "container:$nginx_name" \
  --tmpfs /tmp:rw,size=32m \
  --env PYTHONDONTWRITEBYTECODE=1 \
  -v "$repo_root/scripts/business_upload_proxy_smoke.py:/probe.py:ro" \
  --entrypoint sh "$client_image" -c 'python3 /probe.py'
