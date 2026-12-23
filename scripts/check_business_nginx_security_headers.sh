#!/usr/bin/env bash
set -euo pipefail

# Rendered-response regression for the browser security headers in
# frontend/nginx.conf and frontend/security-headers.conf:
#  - the real configuration passes `nginx -t` in the pinned web image;
#  - SPA navigation, deep links, root static files, immutable assets, missing
#    assets, API successes, API errors and nginx-generated 502 responses each
#    carry exactly one copy of every security header;
#  - the shell and deep links stay revalidated, root static files get the short
#    cache, and immutable assets keep their long cache;
#  - the API keeps its own Cache-Control/WWW-Authenticate/Content-Disposition
#    and does not gain duplicate X-Content-Type-Options copies;
#  - a scaled copy of the same configuration (2 MiB other routes, 3 MiB upload
#    route) returns 413 with the same headers on the document upload route.
# The synthetic upstream and client share the web container's loopback
# namespace on a `none` network. Writable nginx paths are tmpfs mounts, and no
# real document, service, credential or external network is used.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

work="$(mktemp -d "${TMPDIR:-/tmp}/graphiti-nginx-security-smoke.XXXXXX")"
chmod 700 "$work"
nginx_name="graphiti-nginx-security-smoke-nginx-$$"

nginx_image="$(sed -nE 's/^FROM[[:space:]]+(nginx[^[:space:]]+).*/\1/p' frontend/Dockerfile | head -n1)"
[ -n "$nginx_image" ] || { echo 'nginx image not found in frontend/Dockerfile' >&2; exit 1; }
client_image="${BUSINESS_NGINX_SECURITY_SMOKE_CLIENT_IMAGE:-$(sed -nE 's/^FROM[[:space:]]+(python[^[:space:]]+).*/\1/p' server/Dockerfile.business | head -n1)}"
[ -n "$client_image" ] || { echo 'client image not specified' >&2; exit 1; }

cleanup() {
  docker rm -f "$nginx_name" >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT INT TERM HUP

# --- Synthetic static fixture --------------------------------------------
mkdir -p "$work/html/assets"
cat > "$work/html/index.html" <<'EOF'
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <title>synthetic-spa-shell</title>
    <link rel="stylesheet" href="/assets/app.css" />
  </head>
  <body>
    <div id="app">synthetic-spa-shell</div>
    <script type="module" src="/assets/app.js"></script>
  </body>
</html>
EOF
printf '/* synthetic stylesheet */\n' > "$work/html/assets/app.css"
printf 'console.log("synthetic-asset")\n' > "$work/html/assets/app.js"
printf '<svg xmlns="http://www.w3.org/2000/svg"></svg>\n' > "$work/html/favicon.svg"

# --- Configurations ------------------------------------------------------
sed -e 's#http://business-api:8000#http://127.0.0.1:9000#g' \
  frontend/nginx.conf > "$work/nginx.conf"
sed -e 's#http://business-api:8000#http://127.0.0.1:9000#g' \
  -e 's/client_max_body_size 512m;/client_max_body_size 2m;/' \
  -e 's/client_max_body_size 513m;/client_max_body_size 3m;/' \
  frontend/nginx.conf > "$work/nginx-scaled.conf"

nginx_run() {
  docker run --rm --network none \
    --add-host business-api:127.0.0.1 \
    --tmpfs /tmp:rw,size=64m,mode=1777 \
    --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
    --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
    -v "$repo_root/frontend/security-headers.conf:/etc/nginx/snippets/security-headers.conf:ro" \
    -v "$repo_root/frontend/trusted-proxies.conf:/etc/nginx/snippets/trusted-proxies.conf:ro" \
    -v "$1:/etc/nginx/conf.d/default.conf:ro" \
    --entrypoint nginx "$nginx_image" -t
}

nginx_start() {
  docker run -d --rm --name "$nginx_name" --network none \
    --tmpfs /tmp:rw,size=64m,mode=1777 \
    --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
    --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
    -v "$1:/etc/nginx/conf.d/default.conf:ro" \
    -v "$repo_root/frontend/security-headers.conf:/etc/nginx/snippets/security-headers.conf:ro" \
    -v "$repo_root/frontend/trusted-proxies.conf:/etc/nginx/snippets/trusted-proxies.conf:ro" \
    -v "$work/html:/usr/share/nginx/html:ro" \
    --entrypoint nginx "$nginx_image" -g 'daemon off;' >/dev/null

  for _ in $(seq 1 50); do
    docker exec "$nginx_name" wget -q -O /dev/null --timeout=1 http://127.0.0.1:8080/index.html \
      && return 0
    sleep 0.1
  done
  echo 'nginx did not become ready' >&2
  docker logs "$nginx_name" >&2 || true
  exit 1
}

probe() {
  docker run --rm \
    --network "container:$nginx_name" \
    --tmpfs /tmp:rw,size=32m \
    --env PYTHONDONTWRITEBYTECODE=1 \
    -v "$repo_root/scripts/business_nginx_security_headers_smoke.py:/probe.py:ro" \
    --entrypoint python3 "$client_image" /probe.py "$1"
}

# --- Real configuration --------------------------------------------------
nginx_run "$work/nginx.conf"
nginx_start "$work/nginx.conf"
probe full
docker rm -f "$nginx_name" >/dev/null

# --- Scaled upload cap ---------------------------------------------------
nginx_run "$work/nginx-scaled.conf"
nginx_start "$work/nginx-scaled.conf"
probe scaled-413
