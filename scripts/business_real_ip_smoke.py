"""Client-address checks for the business web proxy real-IP trust.

Runs inside a container that shares the loopback namespace of the pinned nginx
containers started by ``check_business_real_ip_smoke.sh``. Two synthetic client
source addresses (127.0.0.2 and 127.0.0.3) send requests either directly to the
web proxy or through a local outer nginx proxy (127.0.0.1), and a synthetic
upstream reports the headers the business API would receive.

Usage: ``python3 business_real_ip_smoke.py [direct|proxy-degraded|proxy-trusted]``.
"""

from __future__ import annotations

import json
import socket
import sys

WEB_PORT = 8080
OUTER_PROXY_PORT = 8081
OUTER_PROXY_ADDRESS = '127.0.0.1'
CLIENT_ADDRESSES = ('127.0.0.2', '127.0.0.3')
SPOOFED_ADDRESS = '198.51.100.7'


def upstream_headers(
    port: int,
    source_address: str,
    *,
    forwarded_for: str | None = None,
    forwarded_proto: str | None = None,
    real_ip: str | None = None,
) -> dict[str, str]:
    headers = [
        'GET /api/probe HTTP/1.1',
        'Host: business-web',
        'Connection: close',
    ]
    if forwarded_for is not None:
        headers.append(f'X-Forwarded-For: {forwarded_for}')
    if forwarded_proto is not None:
        headers.append(f'X-Forwarded-Proto: {forwarded_proto}')
    if real_ip is not None:
        headers.append(f'X-Real-IP: {real_ip}')
    connection = socket.create_connection(
        ('127.0.0.1', port), timeout=10, source_address=(source_address, 0)
    )
    try:
        connection.sendall(('\r\n'.join(headers) + '\r\n\r\n').encode())
        chunks: list[bytes] = []
        while chunk := connection.recv(65536):
            chunks.append(chunk)
    finally:
        connection.close()
    response = b''.join(chunks)
    _, _, body = response.partition(b'\r\n\r\n')
    payload = json.loads(body)
    assert payload['xff'] == '', f'X-Forwarded-For must not reach the API: {payload}'
    assert payload['proto'] == '', f'X-Forwarded-Proto must not reach the API: {payload}'
    return payload


def check(port: int, expected: dict[str, str], label: str) -> None:
    for source in CLIENT_ADDRESSES:
        payload = upstream_headers(port, source)
        assert payload['real_ip'] == expected[source], (
            f'{label}: client {source} should appear as {expected[source]}, '
            f'got {payload["real_ip"]}'
        )
    # Client-supplied forwarding headers must not override the resolved value.
    payload = upstream_headers(
        port,
        CLIENT_ADDRESSES[0],
        forwarded_for=SPOOFED_ADDRESS,
        forwarded_proto='https',
        real_ip=SPOOFED_ADDRESS,
    )
    assert payload['real_ip'] == expected[CLIENT_ADDRESSES[0]], (
        f'{label}: spoofed headers changed the address to {payload["real_ip"]}'
    )


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else 'direct'
    try:
        if mode == 'direct':
            check(WEB_PORT, {source: source for source in CLIENT_ADDRESSES}, 'direct')
        elif mode == 'proxy-degraded':
            check(
                OUTER_PROXY_PORT,
                {source: OUTER_PROXY_ADDRESS for source in CLIENT_ADDRESSES},
                'outer proxy without trust',
            )
        elif mode == 'proxy-trusted':
            check(
                OUTER_PROXY_PORT,
                {source: source for source in CLIENT_ADDRESSES},
                'outer proxy with trust',
            )
        else:
            raise SystemExit(f'unknown mode: {mode}')
    except AssertionError as error:
        print(f'real-IP smoke failed: {error}', file=sys.stderr)
        return 1
    print(f'real-IP smoke passed: {mode}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
