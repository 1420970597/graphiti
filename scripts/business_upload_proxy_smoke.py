"""Small-scale HTTP smoke for the business document upload proxy contract.

Runs inside a container that shares the web container's loopback namespace.
It starts a synthetic upstream on ``127.0.0.1:9000``, then sends bounded
synthetic requests to a scaled copy of ``frontend/nginx.conf`` on
``127.0.0.1:8080`` (2 MiB for other API routes, 3 MiB for the document
registration route; the real values are 512 MiB and 513 MiB).

It checks that:

- the upload route admits a whole multipart request whose file part is at the
  per-file cap, so multipart framing and metadata fit in the headroom;
- the upload route admits a body exactly at its whole-request cap and rejects
  one byte above it with 413 before contacting the upstream;
- other API routes keep the lower whole-request cap;
- the upload body is streamed: the upstream receives bytes while the client is
  still sending (``proxy_request_buffering off``);
- the upstream receives exactly the declared bytes.

Only synthetic bytes are sent. No real document, service, credential, or
external network is used.
"""

from __future__ import annotations

import hashlib
import http.server
import socket
import threading
import time

UPSTREAM = ('127.0.0.1', 9000)
PROXY = ('127.0.0.1', 8080)
READ_SIZE = 64 * 1024
SOCKET_TIMEOUT_SECONDS = 15.0
STREAM_WAIT_SECONDS = 5.0

MIB = 1024 * 1024
OUTER_CAP = 2 * MIB
UPLOAD_CAP = 3 * MIB
METADATA_FIELDS = {
    'corpus_id': 'c' * 200,
    'group_id': 'g' * 200,
    'title': 't' * 500,
    'author': 'a' * 500,
    'source_url': 'https://example.invalid/' + 's' * 1975,
    'authorization_note': 'r' * 2000,
    'usage_note': 'u' * 2000,
    'chunk_min_characters': '0',
    'chunk_max_characters': '4000',
    'chunk_overlap_characters': '400',
    'chunking_strategy_version': 'recursive-boundaries-v2',
}
BOUNDARY = 'synthetic-upload-smoke-boundary'

_state_lock = threading.Lock()
_state = {'received': 0, 'requests': []}


class _Upstream(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler name
        length = int(self.headers.get('Content-Length', '0'))
        digest = hashlib.sha256()
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(READ_SIZE, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)
            with _state_lock:
                _state['received'] += len(chunk)
        with _state_lock:
            _state['requests'].append(
                {
                    'path': self.path,
                    'bytes': length - remaining,
                    'sha256': digest.hexdigest(),
                }
            )
        body = b'{"accepted": true}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


def _multipart(file_bytes: bytes) -> bytes:
    parts = []
    for name, value in METADATA_FIELDS.items():
        parts.append(
            (
                f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            ).encode()
        )
    parts.append(
        (
            f'--{BOUNDARY}\r\n'
            'Content-Disposition: form-data; name="file"; filename="synthetic.pdf"\r\n'
            'Content-Type: application/pdf\r\n\r\n'
        ).encode()
        + file_bytes
        + b'\r\n'
    )
    parts.append(f'--{BOUNDARY}--\r\n'.encode())
    return b''.join(parts)


def _request_head(path: str, length: int) -> bytes:
    return (
        f'POST {path} HTTP/1.1\r\n'
        'Host: web\r\n'
        f'Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n'
        f'Content-Length: {length}\r\n'
        'Connection: close\r\n\r\n'
    ).encode()


def _read_status(sock: socket.socket) -> int | None:
    data = b''
    try:
        while True:
            chunk = sock.recv(READ_SIZE)
            if not chunk:
                break
            data += chunk
    except TimeoutError:
        return None
    if not data:
        return None
    return int(data.split(b'\r\n', 1)[0].split()[1])


def _wait_for_upstream() -> bool:
    deadline = time.monotonic() + STREAM_WAIT_SECONDS
    while time.monotonic() < deadline:
        with _state_lock:
            if _state['received'] > 0:
                return True
        time.sleep(0.01)
    return False


def _send(
    path: str, body: bytes, *, probe_bytes: int | None = None
) -> tuple[int | None, bool | None]:
    sock = socket.create_connection(PROXY, timeout=SOCKET_TIMEOUT_SECONDS)
    try:
        sock.sendall(_request_head(path, len(body)))
        streamed = None
        if probe_bytes is not None:
            sock.sendall(body[:probe_bytes])
            streamed = _wait_for_upstream()
            sock.sendall(body[probe_bytes:])
        else:
            sock.sendall(body)
        return _read_status(sock), streamed
    finally:
        sock.close()


def _declared_only(path: str, length: int) -> int | None:
    sock = socket.create_connection(PROXY, timeout=SOCKET_TIMEOUT_SECONDS)
    try:
        sock.sendall(_request_head(path, length))
        return _read_status(sock)
    finally:
        sock.close()


def _upstream_snapshot() -> tuple[int, list[dict[str, object]]]:
    with _state_lock:
        return len(_state['requests']), list(_state['requests'])


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f'upload proxy smoke failed: {message}')
    print(f'ok - {message}')


def main() -> None:
    upstream = http.server.ThreadingHTTPServer(UPSTREAM, _Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    try:
        # Boundary: a body exactly at the upload route cap is forwarded.
        status, _ = _send('/api/v1/documents', b'q' * UPLOAD_CAP)
        count, requests = _upstream_snapshot()
        _check(status == 200, f'upload route accepts a body exactly at its {UPLOAD_CAP} byte cap')
        _check(
            count == 1 and requests[-1]['bytes'] == UPLOAD_CAP,
            'the upstream receives every byte of the at-cap body',
        )

        # One byte over the upload route cap is rejected before the upstream.
        status = _declared_only('/api/v1/documents', UPLOAD_CAP + 1)
        count, _ = _upstream_snapshot()
        _check(status == 413, 'upload route rejects one byte above its cap with 413')
        _check(count == 1, 'the over-cap request never reaches the upstream')

        # Other API routes keep the lower server-level cap.
        status, _ = _send('/api/v1/other', b'o' * OUTER_CAP)
        count, _ = _upstream_snapshot()
        _check(
            status == 200, f'another API route accepts a body exactly at its {OUTER_CAP} byte cap'
        )
        _check(count == 2, 'the other-route request reaches the upstream')

        status = _declared_only('/api/v1/other', OUTER_CAP + 1)
        count, _ = _upstream_snapshot()
        _check(status == 413, 'another API route rejects one byte above its cap with 413')
        _check(count == 2, 'the over-cap other-route request never reaches the upstream')

        # Multipart overhead: the file part is at the per-file cap, so the whole
        # request is above the outer cap but must pass the upload route. The
        # query string stands in for legacy metadata and must be preserved.
        body = _multipart(b'f' * OUTER_CAP)
        _check(
            OUTER_CAP < len(body) < UPLOAD_CAP,
            'synthetic multipart request exceeds the outer cap but fits the upload cap',
        )
        upload_path = '/api/v1/documents?corpus_id=synthetic'
        status, _ = _send(upload_path, body)
        count, requests = _upstream_snapshot()
        _check(status == 200, 'upload route admits the file cap plus multipart metadata')
        _check(
            count == 3 and requests[-1]['bytes'] == len(body),
            'the upstream receives the whole multipart request',
        )
        _check(
            requests[-1]['path'] == upload_path,
            'the upstream receives the unchanged URI and query string',
        )
        _check(
            requests[-1]['sha256'] == hashlib.sha256(body).hexdigest(),
            'the upstream receives the multipart bytes unmodified',
        )

        # Streaming: the upstream sees bytes while the client is still sending.
        body = _multipart(b'g' * OUTER_CAP)
        status, streamed = _send('/api/v1/documents', body, probe_bytes=len(body) // 2)
        count, requests = _upstream_snapshot()
        _check(streamed is True, 'the upstream receives bytes before the client finishes sending')
        _check(status == 200, 'the streamed upload completes with 200')
        _check(
            count == 4 and requests[-1]['bytes'] == len(body),
            'the streamed upload forwards the whole body',
        )
    finally:
        upstream.shutdown()
        upstream.server_close()
    print('upload proxy smoke passed')


if __name__ == '__main__':
    main()
