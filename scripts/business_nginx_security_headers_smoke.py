"""Rendered-response checks for the business web container security headers.

Runs inside a container that shares the loopback namespace of the pinned nginx
container started by ``check_business_nginx_security_headers.sh``. A synthetic
same-origin upstream plays the business API, so the probe can assert the exact
header set on SPA navigation, static assets, API successes, API errors, nginx
error pages and the document upload route without any real service, document,
credential or external network.

Usage: ``python3 business_nginx_security_headers_smoke.py [full|scaled-413]``.
"""

from __future__ import annotations

import http.client
import http.server
import sys
import threading

PROXY = ('127.0.0.1', 8080)
UPSTREAM = ('127.0.0.1', 9000)
SPA_MARKER = 'synthetic-spa-shell'

EXPECTED_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' blob:; font-src 'self'; connect-src 'self'; "
    "object-src 'none'; frame-src 'none'; worker-src 'none'; "
    "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
EXPECTED_PERMISSIONS = (
    'camera=(), microphone=(), geolocation=(), payment=(), usb=(), clipboard-write=(self)'
)
SECURITY_HEADERS = {
    'Content-Security-Policy': EXPECTED_CSP,
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Referrer-Policy': 'no-referrer',
    'Permissions-Policy': EXPECTED_PERMISSIONS,
}

_received_authorization: list[str | None] = []


class _Upstream(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 10

    def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        try:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path.startswith('/api/v1/attachments/'):
            self._send(
                200,
                b'{"synthetic": "export"}\n',
                {
                    'Content-Type': 'application/octet-stream',
                    'Content-Disposition': 'attachment; filename="synthetic-export.jsonl"',
                    'Cache-Control': 'private, no-store',
                    'X-Content-Type-Options': 'nosniff',
                    'X-Frame-Options': 'DENY',
                    'Referrer-Policy': 'no-referrer',
                },
            )
            return
        if self.path.startswith('/api/v1/auth-error'):
            self._send(
                401,
                b'{"detail": "business login required"}',
                {
                    'Content-Type': 'application/json',
                    'WWW-Authenticate': 'Bearer',
                    'Cache-Control': 'no-store',
                    'X-Content-Type-Options': 'nosniff',
                    'X-Frame-Options': 'DENY',
                    'Referrer-Policy': 'no-referrer',
                },
            )
            return
        _received_authorization.append(self.headers.get('Authorization'))
        self._send(
            200,
            b'{"ok": true}',
            {
                'Content-Type': 'application/json',
                'Cache-Control': 'no-store',
                'X-Content-Type-Options': 'nosniff',
                'X-Frame-Options': 'DENY',
                'Referrer-Policy': 'no-referrer',
            },
        )

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        remaining = int(self.headers.get('Content-Length') or 0)
        while remaining > 0:
            chunk = self.rfile.read(min(65536, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
        self._send(
            200,
            b'{"uploaded": true}',
            {
                'Content-Type': 'application/json',
                'X-Content-Type-Options': 'nosniff',
                'X-Frame-Options': 'DENY',
                'Referrer-Policy': 'no-referrer',
            },
        )

    def log_message(self, *args: object) -> None:
        pass


def request(
    path: str,
    *,
    method: str = 'GET',
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, list[tuple[str, str]], bytes]:
    connection = http.client.HTTPConnection(*PROXY, timeout=30)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        return response.status, response.getheaders(), payload
    finally:
        connection.close()


def header_values(pairs: list[tuple[str, str]], name: str) -> list[str]:
    return [value for key, value in pairs if key.lower() == name.lower()]


def check_security_headers(pairs: list[tuple[str, str]], label: str) -> None:
    for name, expected in SECURITY_HEADERS.items():
        values = header_values(pairs, name)
        assert values == [expected], (
            f'{label}: {name} should appear exactly once as {expected!r}, got {values!r}'
        )
    assert header_values(pairs, 'Strict-Transport-Security') == [], (
        f'{label}: HSTS must not be sent over HTTP'
    )


def check_cache_control(pairs: list[tuple[str, str]], expected: str, label: str) -> None:
    values = header_values(pairs, 'Cache-Control')
    assert values == [expected], (
        f'{label}: Cache-Control should be exactly [{expected!r}], got {values!r}'
    )


def start_upstream() -> http.server.ThreadingHTTPServer:
    server = http.server.ThreadingHTTPServer(UPSTREAM, _Upstream)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def check_full() -> None:
    upstream = start_upstream()
    try:
        status, pairs, payload = request('/')
        assert status == 200, status
        assert SPA_MARKER.encode() in payload
        assert header_values(pairs, 'Content-Type')[0].startswith('text/html')
        check_security_headers(pairs, 'GET /')
        check_cache_control(pairs, 'no-cache', 'GET /')

        status, pairs, payload = request('/workspace/scenarios/42')
        assert status == 200, status
        assert SPA_MARKER.encode() in payload, 'deep link must fall back to the SPA shell'
        check_security_headers(pairs, 'GET /workspace/scenarios/42')
        check_cache_control(pairs, 'no-cache', 'GET /workspace/scenarios/42')

        status, pairs, payload = request('/favicon.svg')
        assert status == 200, status
        assert b'<svg' in payload
        check_security_headers(pairs, 'GET /favicon.svg')
        check_cache_control(pairs, 'public, max-age=3600', 'GET /favicon.svg')

        status, pairs, payload = request('/assets/app.js')
        assert status == 200, status
        assert b'synthetic-asset' in payload
        check_security_headers(pairs, 'GET /assets/app.js')
        check_cache_control(pairs, 'public, max-age=31536000, immutable', 'GET /assets/app.js')

        status, pairs, _ = request('/assets/missing.js')
        assert status == 404, status
        check_security_headers(pairs, 'GET /assets/missing.js')

        token = 'synthetic-session-token'
        status, pairs, payload = request(
            '/api/v1/items', headers={'Authorization': f'Bearer {token}'}
        )
        assert status == 200, status
        assert payload == b'{"ok": true}'
        assert _received_authorization == [f'Bearer {token}'], _received_authorization
        check_security_headers(pairs, 'GET /api/v1/items')
        check_cache_control(pairs, 'no-store', 'GET /api/v1/items')

        status, pairs, _ = request('/api/v1/auth-error')
        assert status == 401, status
        assert header_values(pairs, 'WWW-Authenticate') == ['Bearer']
        check_security_headers(pairs, 'GET /api/v1/auth-error')
        check_cache_control(pairs, 'no-store', 'GET /api/v1/auth-error')

        status, pairs, _ = request('/api/v1/attachments/export-1')
        assert status == 200, status
        assert header_values(pairs, 'Content-Disposition') == [
            'attachment; filename="synthetic-export.jsonl"'
        ]
        check_security_headers(pairs, 'GET /api/v1/attachments/export-1')
        check_cache_control(pairs, 'private, no-store', 'GET /api/v1/attachments/export-1')

        status, pairs, payload = request(
            '/api/v1/documents',
            method='POST',
            headers={'Content-Type': 'application/octet-stream'},
            body=b'synthetic document bytes',
        )
        assert status == 200, status
        assert payload == b'{"uploaded": true}'
        check_security_headers(pairs, 'POST /api/v1/documents')
    finally:
        upstream.shutdown()
        upstream.server_close()

    status, pairs, _ = request('/api/v1/items')
    assert status == 502, status
    check_security_headers(pairs, 'GET /api/v1/items (upstream down)')


def check_scaled_413() -> None:
    upstream = start_upstream()
    try:
        status, pairs, _ = request(
            '/api/v1/documents',
            method='POST',
            headers={'Content-Type': 'application/octet-stream'},
            body=b'\0' * (4 * 1024 * 1024),
        )
        assert status == 413, status
        check_security_headers(pairs, 'POST /api/v1/documents (over cap)')
    finally:
        upstream.shutdown()
        upstream.server_close()


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else 'full'
    try:
        if mode == 'full':
            check_full()
        elif mode == 'scaled-413':
            check_scaled_413()
        else:
            raise SystemExit(f'unknown mode: {mode}')
    except AssertionError as error:
        print(f'nginx security header smoke failed: {error}', file=sys.stderr)
        return 1
    print(f'nginx security header smoke passed: {mode}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
