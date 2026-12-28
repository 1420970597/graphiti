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
- fixed-length and chunked uploads both reach the upstream before the client
  finishes sending the body;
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
from collections.abc import Iterator
from typing import TypedDict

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
    'title': '例' * 500,
    'author': 'a' * 500,
    'source_url': 'https://example.invalid/' + 's' * 1975,
    'authorization_note': '授' * 2000,
    'usage_note': '📝' * 2000,
    'chunk_min_characters': '0',
    'chunk_max_characters': '4000',
    'chunk_overlap_characters': '400',
    'chunking_strategy_version': 'recursive-boundaries-v2',
}
BOUNDARY = 'synthetic-upload-smoke-boundary'


class _UpstreamState(TypedDict):
    received: int
    requests: list[dict[str, object]]


_state_lock = threading.Lock()
_state: _UpstreamState = {'received': 0, 'requests': []}


class _Upstream(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def _read_bytes(self, remaining: int) -> Iterator[bytes]:
        while remaining > 0:
            chunk = self.rfile.read(min(READ_SIZE, remaining))
            if not chunk:
                raise EOFError('synthetic request ended before its declared length')
            remaining -= len(chunk)
            yield chunk

    def _body_chunks(self) -> Iterator[bytes]:
        if self.headers.get('Transfer-Encoding') != 'chunked':
            yield from self._read_bytes(int(self.headers.get('Content-Length', '0')))
            return
        while size := int(self.rfile.readline(), 16):
            yield from self._read_bytes(size)
            self.rfile.read(2)  # Chunk terminator.
        self.rfile.readline()  # End of the empty trailer section.

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler name
        digest = hashlib.sha256()
        received = 0
        for chunk in self._body_chunks():
            digest.update(chunk)
            received += len(chunk)
            with _state_lock:
                _state['received'] += len(chunk)
        with _state_lock:
            _state['requests'].append(
                {
                    'path': self.path,
                    'bytes': received,
                    'sha256': digest.hexdigest(),
                    'host': self.headers.get('Host'),
                    'client_ip': self.headers.get('X-Real-IP'),
                }
            )
        body = b'{"accepted": true}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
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


def _request_head(path: str, length: int | None) -> bytes:
    framing = 'Transfer-Encoding: chunked' if length is None else f'Content-Length: {length}'
    return (
        f'POST {path} HTTP/1.1\r\n'
        'Host: web\r\n'
        f'Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n'
        f'{framing}\r\n'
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


def _wait_for_upstream(previous_bytes: int) -> bool:
    deadline = time.monotonic() + STREAM_WAIT_SECONDS
    while time.monotonic() < deadline:
        with _state_lock:
            if _state['received'] > previous_bytes:
                return True
        time.sleep(0.01)
    return False


def _send(
    path: str, body: bytes, *, streaming: bool = False, chunked: bool = False
) -> tuple[int | None, bool | None]:
    def send_part(sock: socket.socket, part: bytes) -> None:
        if chunked:
            sock.sendall(f'{len(part):x}\r\n'.encode() + part + b'\r\n')
        else:
            sock.sendall(part)

    with _state_lock:
        previous_bytes = _state['received']
    sock = socket.create_connection(PROXY, timeout=SOCKET_TIMEOUT_SECONDS)
    try:
        sock.sendall(_request_head(path, None if chunked else len(body)))
        streamed = None
        if streaming:
            middle = len(body) // 2
            send_part(sock, body[:middle])
            streamed = _wait_for_upstream(previous_bytes)
            send_part(sock, body[middle:])
        else:
            send_part(sock, body)
        if chunked:
            sock.sendall(b'0\r\n\r\n')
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
            requests[-1]['host'] == 'web' and requests[-1]['client_ip'] == '127.0.0.1',
            'the upload inherits proxy Host and X-Real-IP headers',
        )
        _check(
            requests[-1]['sha256'] == hashlib.sha256(body).hexdigest(),
            'the upstream receives the multipart bytes unmodified',
        )

        # For both request framings, the upstream must see newly received bytes
        # before the client sends the remainder.
        body = _multipart(b'g' * OUTER_CAP)
        for chunked, framing in [(False, 'Content-Length'), (True, 'chunked')]:
            status, streamed = _send('/api/v1/documents', body, streaming=True, chunked=chunked)
            _, requests = _upstream_snapshot()
            _check(streamed is True, f'{framing}: upstream receives bytes before upload finishes')
            _check(status == 200, f'{framing}: streamed upload completes with 200')
            _check(
                requests[-1]['bytes'] == len(body)
                and requests[-1]['sha256'] == hashlib.sha256(body).hexdigest(),
                f'{framing}: upstream receives the exact streamed body',
            )
    finally:
        upstream.shutdown()
        upstream.server_close()
    print('upload proxy smoke passed')


if __name__ == '__main__':
    main()
