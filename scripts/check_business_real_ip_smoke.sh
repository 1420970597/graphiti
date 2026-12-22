#!/usr/bin/env bash
set -euo pipefail

# Prove the outer TLS proxy client-address contract of frontend/nginx.conf:
#  - the real configuration passes `nginx -t` with the tracked inert snippet
#    and with an opted-in trusted-proxy snippet;
#  - direct clients keep distinct X-Real-IP values and client-supplied
#    forwarding headers are ignored;
#  - with a local outer proxy but no trust, every client collapses to the
#    proxy address (the documented login rate-limit degradation);
#  - trusting only that proxy restores the distinct client addresses and a
#    client-supplied X-Forwarded-For cannot override them;
#  - trusting an unrelated address leaves the proxy untrusted.
# Every container shares one loopback namespace on a `none` network, so the
# smoke needs no address pool, published port, real service, credential or
# external network. In a real deployment, Docker port publishing/NAT can
# change the source address the web container observes; an operator must list
# the actual observed outer-proxy peer, not assume the proxy's host address.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

work="$(mktemp -d "${TMPDIR:-/tmp}/graphiti-real-ip-smoke.XXXXXX")"
chmod 700 "$work"
prefix="graphiti-real-ip-smoke-$$"
hub_name="$prefix-hub"
web_name="$prefix-web"
upstream_name="$prefix-upstream"
outer_name="$prefix-outer"

nginx_image="$(sed -nE 's/^FROM[[:space:]]+(nginx[^[:space:]]+).*/\1/p' frontend/Dockerfile | head -n1)"
[ -n "$nginx_image" ] || { echo 'nginx image not found in frontend/Dockerfile' >&2; exit 1; }
client_image="${BUSINESS_REAL_IP_SMOKE_CLIENT_IMAGE:-$(sed -nE 's/^FROM[[:space:]]+(python[^[:space:]]+).*/\1/p' server/Dockerfile.business | head -n1)}"
[ -n "$client_image" ] || { echo 'client image not specified' >&2; exit 1; }

cleanup() {
  docker rm -f "$web_name" "$outer_name" "$upstream_name" "$hub_name" >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT INT TERM HUP

# --- Synthetic upstream, outer proxy and configuration variants ----------
cat > "$work/upstream.conf" <<'EOF'
server {
    listen 127.0.0.1:9000;
    server_name _;
    location / {
        default_type application/json;
        return 200 '{"real_ip":"$http_x_real_ip","xff":"$http_x_forwarded_for","proto":"$http_x_forwarded_proto"}';
    }
}
EOF

# The outer proxy is the only hop between the clients and the web proxy and
# uses the conventional append behavior for X-Forwarded-For.
cat > "$work/outer.conf" <<'EOF'
server {
    listen 127.0.0.1:8081;
    server_name _;
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
EOF

sed -e 's#http://business-api:8000#http://127.0.0.1:9000#g' \
  frontend/nginx.conf > "$work/nginx.conf"

# Matches the loopback peer address of the outer proxy in this harness.
cat > "$work/trusted-proxy.conf" <<'EOF'
set_real_ip_from 127.0.0.1/32;
real_ip_header X-Forwarded-For;
real_ip_recursive on;
EOF

cat > "$work/unrelated-proxy.conf" <<'EOF'
set_real_ip_from 127.0.0.9/32;
real_ip_header X-Forwarded-For;
real_ip_recursive on;
EOF

# --- Syntax checks with the real configuration --------------------------
nginx_test() {
  docker run --rm --network none \
    --add-host business-api:127.0.0.1 \
    --tmpfs /tmp:rw,size=64m,mode=1777 \
    --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
    --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
    -v "$work/nginx.conf:/etc/nginx/conf.d/default.conf:ro" \
    -v "$repo_root/frontend/security-headers.conf:/etc/nginx/snippets/security-headers.conf:ro" \
    -v "$1:/etc/nginx/snippets/trusted-proxies.conf:ro" \
    --entrypoint nginx "$nginx_image" -t
}

nginx_test "$repo_root/frontend/trusted-proxies.conf"
nginx_test "$work/trusted-proxy.conf"

# --- Shared loopback namespace ------------------------------------------
docker run -d --rm --name "$hub_name" --network none \
  --entrypoint sleep "$nginx_image" 600 >/dev/null

nginx_aux() {
  local name="$1" config="$2"
  docker run -d --rm --name "$name" --network "container:$hub_name" \
    --read-only \
    --tmpfs /tmp:rw,size=16m,mode=1777 \
    --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
    --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
    -v "$config:/etc/nginx/conf.d/default.conf:ro" \
    --entrypoint nginx "$nginx_image" -g 'daemon off;' >/dev/null
}

nginx_aux "$upstream_name" "$work/upstream.conf"
nginx_aux "$outer_name" "$work/outer.conf"

start_web() {
  docker run -d --rm --name "$web_name" --network "container:$hub_name" \
    --read-only \
    --tmpfs /tmp:rw,size=16m,mode=1777 \
    --tmpfs /var/log/nginx:rw,size=8m,mode=777 \
    --tmpfs /var/cache/nginx:rw,size=8m,mode=777 \
    -v "$work/nginx.conf:/etc/nginx/conf.d/default.conf:ro" \
    -v "$repo_root/frontend/security-headers.conf:/etc/nginx/snippets/security-headers.conf:ro" \
    -v "$1:/etc/nginx/snippets/trusted-proxies.conf:ro" \
    --entrypoint nginx "$nginx_image" -g 'daemon off;' >/dev/null

  for _ in $(seq 1 50); do
    docker exec "$web_name" wget -q -O /dev/null --timeout=1 http://127.0.0.1:8080/index.html \
      && return 0
    sleep 0.1
  done
  echo 'web nginx did not become ready' >&2
  docker logs "$web_name" >&2 || true
  exit 1
}

stop_web() {
  docker rm -f "$web_name" >/dev/null 2>&1 || true
}

probe() {
  docker run --rm --network "container:$hub_name" \
    --read-only \
    --tmpfs /tmp:rw,size=32m \
    --env PYTHONDONTWRITEBYTECODE=1 \
    -v "$repo_root/scripts/business_real_ip_smoke.py:/probe.py:ro" \
    --entrypoint python3 "$client_image" /probe.py "$1"
}

# Direct clients keep their own addresses; spoofed headers are ignored.
start_web "$repo_root/frontend/trusted-proxies.conf"
probe direct
stop_web

# Behind the outer proxy with the inert default, all clients share its address.
start_web "$repo_root/frontend/trusted-proxies.conf"
probe proxy-degraded
stop_web

# Trusting an address that is not the actual proxy changes nothing.
start_web "$work/unrelated-proxy.conf"
probe proxy-degraded
stop_web

# Trusting only the actual proxy restores distinct client addresses.
start_web "$work/trusted-proxy.conf"
probe proxy-trusted
stop_web
