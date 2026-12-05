"""A PyPI-like HTTP index for the installer layer.

The installer cases need an index whose project pages change in the middle of a sequence, that
sends the cache headers PyPI sends, and that records what the installers asked for. This module is
that index: a thread of the test session serving PEP 503 pages on ``127.0.0.1``.

A *sequence* is one prefix of the index (``/<sequence>/<project>/`` for a page and
``/<sequence>/files/<filename>`` for a file) with a cache lifetime of its own, a set of *manifest*
projects whose page the test publishes step by step, and a request log. Every other project's page
is the mirror's listing, which never changes, or, in proxy mode, PyPI's page for it fetched at
request time. The bytes of every file come from one wheelhouse on disk that no case changes.

Page responses carry ``Cache-Control: max-age=<seconds>, public`` and a strong ``ETag`` (the
quoted SHA-256 of the body), and a request whose ``If-None-Match`` equals the current tag gets
``304``: the two headers PyPI sends, which is what makes an installer's cached page fresh or stale.
"""

from __future__ import annotations

import contextlib
import hashlib
import html.parser
import http.client
import http.server
import json
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from packaging.utils import canonicalize_name

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path
    from typing import IO

#: How long one request handler may wait on its socket between two bytes, and how long a whole
#: connection may live: a client that sends no request line, trickles its bytes or stops reading
#: cannot hold a handler (or the teardown that joins it) for longer.
HANDLER_TIMEOUT_SECONDS = 20.0
CONNECTION_DEADLINE_SECONDS = 120.0

#: How long the teardown waits, in all, for the handler threads that remain after the connections
#: were closed. A handler still alive then fails the teardown.
HANDLER_JOIN_SECONDS = 15.0

#: How long a direct read by the test, or one upstream fetch of the proxy mode, may take.
DIRECT_TIMEOUT_SECONDS = 20.0
UPSTREAM_TIMEOUT_SECONDS = 60.0

#: How long a step's check waits, in all, for the requests still being answered. The longest a
#: request can last is one upstream fetch and one write to a client that has stopped reading.
IN_FLIGHT_SECONDS = UPSTREAM_TIMEOUT_SECONDS + HANDLER_TIMEOUT_SECONDS

#: The header a direct read by the test carries, so the log can tell it from an installer's request.
#: Its value is a token of that one read, so the log can tell it from every other direct read too.
DIRECT_HEADER = "X-Docs-Direct"

#: How many bytes one write of a response body carries, so the count is of completed writes.
WRITE_CHUNK_BYTES = 65536

#: How long the teardown waits for the serving thread.
JOIN_TIMEOUT_SECONDS = 30.0

PYPI_SIMPLE = "https://pypi.org/simple"


_HASH_FRAGMENT = re.compile(r"sha256=(?P<digest>[0-9a-f]{64})")


@dataclass(frozen=True)
class Listed:
    """One file a project page lists: its filename and the SHA-256 of its bytes."""

    filename: str
    sha256: str


@dataclass(frozen=True)
class LoggedRequest:
    """One request the index answered.

    Attributes:
        sequence: The prefix the request named.
        method: The HTTP method.
        path: The request path, as sent.
        kind: ``page`` (a project page), ``file`` (a distribution file) or ``other``.
        conditional: Whether the request carried ``If-None-Match``.
        status: The status of the response.
        sent: The body bytes of the writes that completed.
        time: ``time.monotonic()`` when the response was finished.
        project: The canonical project name of a page request, else an empty string.
        filename: The filename of a file request, else an empty string.
        direct: Whether the request was a direct read by the test and not an installer's.
        upstream: For a relayed page, the upstream status or the transport or parse error.
        complete: Whether every write of the response completed (what the client read is its own).
        began: ``time.monotonic()`` when the request arrived.
        upstream_seconds: For a relayed page, how long the fetch from upstream took.
        token: The value of the direct header, else an empty string.

    """

    sequence: str
    method: str
    path: str
    kind: str
    conditional: bool
    status: int
    sent: int
    time: float
    project: str = ""
    filename: str = ""
    direct: bool = False
    upstream: str = ""
    complete: bool = True
    began: float = 0.0
    upstream_seconds: float = 0.0
    token: str = ""


@dataclass(frozen=True)
class InFlight:
    """A request that arrived and has no record yet: its handler is still answering it.

    Attributes:
        method: The HTTP method.
        path: The request path, as sent.
        began: ``time.monotonic()`` when the request arrived.

    """

    method: str
    path: str
    began: float


@dataclass
class IndexSequence:
    """One prefix of the index."""

    name: str
    max_age: int
    manifest_projects: frozenset[str]
    proxy: bool = False
    mirror: bool = True
    stopped: bool = False
    pages: dict[str, bytes] = field(default_factory=dict)
    log: list[LoggedRequest] = field(default_factory=list)
    in_flight: dict[object, InFlight] = field(default_factory=dict)


def page_body(listing: Iterable[Listed]) -> bytes:
    """Write a PEP 503 project page: one link per file, each with its ``sha256`` fragment."""
    links = "\n".join(
        f'<a href="../files/{item.filename}#sha256={item.sha256}">{item.filename}</a><br/>'
        for item in listing
    )
    return f"<!DOCTYPE html>\n<html><body>\n{links}\n</body></html>\n".encode()


def entity_tag(body: bytes) -> str:
    """The strong ``ETag`` of a page body: the quoted SHA-256 of its bytes."""
    return f'"{hashlib.sha256(body).hexdigest()}"'


@dataclass(frozen=True)
class PageLink:
    """One anchor of a project page as an installer reads it.

    Attributes:
        target: The ``href`` without its fragment.
        filename: The last path segment of the target, unquoted.
        sha256: The hash the fragment carries, or ``None`` when it carries none.

    """

    target: str
    filename: str
    sha256: str | None


class _AnchorReader(html.parser.HTMLParser):
    """Collect the anchors of a page. Comments, text and other tags are not links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[PageLink] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record an anchor that has an ``href``."""
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href is None:
            return
        parts = urlsplit(href)
        found = _HASH_FRAGMENT.fullmatch(parts.fragment)
        self.links.append(
            PageLink(
                target=parts._replace(fragment="").geturl(),
                filename=unquote(parts.path.rsplit("/", 1)[-1]),
                sha256=found["digest"] if found else None,
            )
        )


def page_links(body: bytes) -> list[PageLink]:
    """Every anchor of a project page, in page order, read with an HTML parser."""
    reader = _AnchorReader()
    reader.feed(body.decode("utf-8"))
    reader.close()
    return reader.links


def listed_in(body: bytes) -> list[Listed]:
    """The files a page lists with a hash, in page order."""
    return [Listed(link.filename, link.sha256) for link in page_links(body) if link.sha256]


def distribution_project(filename: str) -> str:
    """The canonical project name a wheel filename belongs to."""
    return str(canonicalize_name(filename.split("-", 1)[0]))


def file_sha256(path: Path) -> str:
    """The hexadecimal SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ranges(header: str, size: int) -> tuple[int, int] | None:
    """Resolve a single ``Range: bytes=...`` request to inclusive offsets, or ``None``.

    A suffix range (``bytes=-N``), a bounded one and an open-ended one are understood; a header that
    names several ranges, or none that fit the file, is answered with the whole body.
    """
    found = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if found is None or (found[1] == "" and found[2] == ""):
        return None
    if found[1] == "":
        length = min(int(found[2]), size)
        return (size - length, size - 1) if length > 0 else None
    start = int(found[1])
    end = size - 1 if found[2] == "" else min(int(found[2]), size - 1)
    return (start, end) if start <= end and start < size else None


def http_get(
    url: str, headers: Mapping[str, str], seconds: float
) -> tuple[int, Mapping[str, str], bytes]:
    """Read a URL with ``http.client``, within one deadline for the whole operation.

    No proxy is ever used. A timer closes the connection at the deadline, so a body that trickles
    in (each byte inside a socket timeout) still ends there.

    Raises:
        TimeoutError: When the operation did not finish within ``seconds``.

    """
    parts = urlsplit(url)
    connect = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    connection = connect(parts.hostname or "", parts.port, timeout=seconds)
    expired = threading.Event()
    held: list[socket.socket] = []

    def abort() -> None:
        expired.set()
        for held_socket in held:
            with contextlib.suppress(OSError):
                held_socket.shutdown(socket.SHUT_RDWR)

    timer = threading.Timer(seconds, abort)
    timer.daemon = True
    timer.start()
    try:
        connection.connect()
        if connection.sock is not None:
            held.append(connection.sock)  # the response takes over the connection's own reference
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        connection.request("GET", target, headers=dict(headers))
        response = connection.getresponse()
        body = response.read()
        return response.status, dict(response.getheaders()), body
    except (OSError, http.client.HTTPException) as error:
        if expired.is_set():
            message = f"{url} did not finish within {seconds} s"
            raise TimeoutError(message) from error
        raise
    finally:
        timer.cancel()
        connection.close()


class _Server(http.server.ThreadingHTTPServer):
    """The HTTP server: a thread per connection, all tracked so the teardown can end them.

    The threads are daemons and the server does not join them by itself. It remembers each handler
    thread and its connection, closes every open connection at shutdown and then joins the
    handlers against one deadline.
    """

    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], index: IndexServer) -> None:
        super().__init__(address, _Handler)
        self.index = index
        self._tracked = threading.Lock()
        self._handlers: set[threading.Thread] = set()
        self._connections: set[socket.socket] = set()

    def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        """Start a handler thread for a connection and remember both."""
        thread = threading.Thread(
            target=self.process_request_thread, args=(request, client_address), daemon=True
        )
        with self._tracked:
            self._handlers.add(thread)
            self._connections.add(request)
        thread.start()

    def process_request_thread(
        self, request: socket.socket, client_address: tuple[str, int]
    ) -> None:
        """Handle one connection within its deadline, then forget it."""

        def cut() -> None:
            with contextlib.suppress(OSError):
                request.shutdown(socket.SHUT_RDWR)

        timer = threading.Timer(CONNECTION_DEADLINE_SECONDS, cut)
        timer.daemon = True
        timer.start()
        try:
            super().process_request_thread(request, client_address)
        finally:
            timer.cancel()
            with self._tracked:
                self._handlers.discard(threading.current_thread())
                self._connections.discard(request)

    def handlers(self) -> list[threading.Thread]:
        """The handler threads that are still running."""
        with self._tracked:
            return [thread for thread in self._handlers if thread.is_alive()]

    def drain(self, seconds: float) -> list[threading.Thread]:
        """Close every open connection and join the handlers against one deadline.

        Returns:
            The handler threads still alive when the deadline passed.

        """
        with self._tracked:
            connections = list(self._connections)
            handlers = list(self._handlers)
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        deadline = time.monotonic() + seconds
        for thread in handlers:
            thread.join(max(deadline - time.monotonic(), 0.0))
        return [thread for thread in handlers if thread.is_alive()]


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answer one request: a page, a file, or a refusal."""

    protocol_version = "HTTP/1.0"
    timeout = HANDLER_TIMEOUT_SECONDS
    server: _Server

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the console quiet; the structured log records every request."""

    def do_GET(self) -> None:
        """Answer a GET."""
        self._answer(send_body=True)

    def do_HEAD(self) -> None:
        """Answer a HEAD with the headers of the GET and no body."""
        self._answer(send_body=False)

    def _answer(self, *, send_body: bool) -> None:
        self.began = time.monotonic()
        index = self.server.index
        segments = [unquote(part) for part in urlsplit(self.path).path.split("/") if part]
        sequence = index.sequences.get(segments[0]) if segments else None
        if sequence is not None:
            index.arrive(sequence, self)
        outcome = Outcome()
        if sequence is None or len(segments) not in {2, 3}:
            self._send(404, b"not found\n", outcome, send_body=send_body)
            index.record(sequence, self, "other", outcome)
            return
        if sequence.stopped:
            self._send(
                503,
                b"the sequence is stopped\n",
                outcome,
                headers={"Cache-Control": "no-store"},
                send_body=send_body,
            )
            kind = "file" if segments[1] == "files" else "page"
            index.record(sequence, self, kind, outcome)
            return
        if segments[1] == "files" and len(segments) == 3:
            outcome.filename = segments[2]
            self._serve_file(index, outcome, segments[2], send_body=send_body)
            index.record(sequence, self, "file", outcome)
            return
        outcome.project = str(canonicalize_name(segments[1]))
        self._serve_page(index, sequence, outcome, send_body=send_body)
        index.record(sequence, self, "page", outcome)

    def _serve_page(
        self, index: IndexServer, sequence: IndexSequence, outcome: Outcome, *, send_body: bool
    ) -> None:
        """Answer a page request: 200, 304 or 404 with the lifetime and a tag, 502 with no-store."""
        project = outcome.project
        content_type = "text/html; charset=utf-8"
        if project in sequence.manifest_projects:
            with index.lock:
                body = sequence.pages.get(project)
        elif sequence.proxy:
            fetching = time.monotonic()
            relayed = index.relay(project, self.headers.get("Accept", "text/html"))
            outcome.upstream_seconds = time.monotonic() - fetching
            outcome.upstream = relayed.outcome
            if relayed.status == 502:
                self._send(
                    502,
                    relayed.message,
                    outcome,
                    headers={"Cache-Control": "no-store"},
                    send_body=send_body,
                )
                return
            body = relayed.body if relayed.status == 200 else None
            content_type = relayed.content_type
        else:
            body = index.mirror_pages.get(project) if sequence.mirror else None
        cache = f"max-age={sequence.max_age}, public"
        if body is None:
            missing = b"no such project\n"
            headers = {"ETag": entity_tag(missing), "Cache-Control": cache}
            self._send(404, missing, outcome, headers=headers, send_body=send_body)
            return
        tag = entity_tag(body)
        headers = {"ETag": tag, "Cache-Control": cache}
        offered = [
            token.strip().removeprefix("W/")
            for token in self.headers.get("If-None-Match", "").split(",")
        ]
        if tag in offered:
            self._send(304, b"", outcome, headers=headers, send_body=False)
            return
        headers["Content-Type"] = content_type
        self._send(200, body, outcome, headers=headers, send_body=send_body)

    def _serve_file(
        self, index: IndexServer, outcome: Outcome, filename: str, *, send_body: bool
    ) -> None:
        path = index.find_file(filename)
        if path is None:
            self._send(404, b"no such file\n", outcome, send_body=send_body)
            return
        content = path.read_bytes()
        window = read_ranges(self.headers.get("Range", ""), len(content))
        headers = {"Content-Type": "application/octet-stream", "Accept-Ranges": "bytes"}
        if window is None:
            self._send(200, content, outcome, headers=headers, send_body=send_body)
            return
        start, end = window
        headers["Content-Range"] = f"bytes {start}-{end}/{len(content)}"
        self._send(206, content[start : end + 1], outcome, headers=headers, send_body=send_body)

    def _send(
        self,
        status: int,
        body: bytes,
        outcome: Outcome,
        *,
        headers: Mapping[str, str] | None = None,
        send_body: bool,
    ) -> None:
        outcome.status = status
        try:
            self.send_response(status)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            if status != 304:
                self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if send_body and body:
                write_counted(self.wfile, body, outcome, WRITE_CHUNK_BYTES)
        except (OSError, ValueError):
            outcome.complete = False
        self.close_connection = True


def write_counted(stream: IO[bytes], body: bytes, outcome: Outcome, chunk_size: int) -> None:
    """Write a body in chunks and count the bytes of the writes that completed.

    A write that fails leaves ``outcome.sent`` at the bytes of the writes before it, and the
    failure propagates to the caller, which marks the answer as cut.
    """
    for start in range(0, len(body), chunk_size):
        chunk = body[start : start + chunk_size]
        stream.write(chunk)
        outcome.sent += len(chunk)
    stream.flush()


@dataclass
class Outcome:
    """What a handler did with one request, for the log."""

    status: int = 0
    sent: int = 0
    project: str = ""
    filename: str = ""
    upstream: str = ""
    complete: bool = True
    upstream_seconds: float = 0.0


@dataclass(frozen=True)
class Relayed:
    """The upstream's answer to a relayed page, or the failure that stands for it."""

    status: int
    body: bytes
    content_type: str
    outcome: str
    message: bytes = b""


class IndexServer:
    """The index: a listening socket, a serving thread and the sequences it serves.

    Args:
        staged: The directory that holds the staged builds and fixture wheels (never changed).
        mirror: The directory that holds the mirror's wheels (never changed), or ``None``.
        upstream: The base URL of the simple index the proxy mode relays.

    """

    def __init__(self, staged: Path, mirror: Path | None, upstream: str = PYPI_SIMPLE) -> None:
        self.directories = [staged, *([mirror] if mirror is not None else [])]
        self.upstream = upstream.rstrip("/")
        self.lock = threading.Lock()
        self._finished = threading.Condition(self.lock)
        self.sequences: dict[str, IndexSequence] = {}
        self._unrouted: list[LoggedRequest] = []
        self._digests: dict[str, str] = {}
        self.mirror_pages: dict[str, bytes] = {}
        if mirror is not None:
            projects: dict[str, list[Listed]] = {}
            for wheel in sorted(mirror.glob("*.whl")):
                projects.setdefault(distribution_project(wheel.name), []).append(
                    Listed(wheel.name, self.digest(wheel.name))
                )
            self.mirror_pages = {name: page_body(listing) for name, listing in projects.items()}
        self._httpd: _Server | None = None
        self._thread: threading.Thread | None = None
        self._serving = False
        self.port = 0

    # ----- lifecycle ----------------------------------------------------------------------------

    def start(self) -> None:
        """Bind an ephemeral port on the loopback interface and start serving."""
        self._httpd = _Server(("127.0.0.1", 0), self)
        self.port = int(self._httpd.server_address[1])
        thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
        )
        thread.start()
        self._thread = thread
        self._serving = True

    def close(self) -> None:
        """Stop serving only if serving started, close the sockets, join every thread.

        Every step is bounded: the serving thread has a timeout, the open connections are closed
        and the handler threads are joined against one deadline, and one still alive fails the
        teardown. The steps run even if an earlier one failed, and the first failure is raised
        afterwards.
        """
        failures: list[BaseException] = []
        httpd, thread = self._httpd, self._thread
        if httpd is not None and self._serving:
            try:
                httpd.shutdown()
                self._serving = False
            except BaseException as error:  # noqa: BLE001 - reported after the other steps ran
                failures.append(error)
        if thread is not None:
            thread.join(JOIN_TIMEOUT_SECONDS)
            if thread.is_alive():
                failures.append(RuntimeError("the serving thread did not stop"))
        if httpd is not None:
            try:
                httpd.server_close()
            except BaseException as error:  # noqa: BLE001
                failures.append(error)
            alive = httpd.drain(HANDLER_JOIN_SECONDS)
            if alive:
                failures.append(RuntimeError(f"{len(alive)} handler thread(s) did not stop"))
        self._httpd = None
        self._thread = None
        if failures:
            raise failures[0]

    def handler_threads(self) -> list[threading.Thread]:
        """The handler threads that are running now."""
        return self._httpd.handlers() if self._httpd is not None else []

    @property
    def url(self) -> str:
        """The base URL of the server."""
        return f"http://127.0.0.1:{self.port}"

    # ----- files and digests --------------------------------------------------------------------

    def find_file(self, filename: str) -> Path | None:
        """Find a distribution file by name in the wheelhouse directories."""
        if "/" in filename or filename.startswith("."):
            return None
        for directory in self.directories:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        return None

    def digest(self, filename: str) -> str:
        """The SHA-256 of a wheelhouse file (the wheelhouse never changes, so it is read once)."""
        with self.lock:
            known = self._digests.get(filename)
        if known is not None:
            return known
        path = self.find_file(filename)
        if path is None:
            message = f"{filename} is in no wheelhouse directory: {self.directories}"
            raise FileNotFoundError(message)
        digest = file_sha256(path)
        with self.lock:
            self._digests[filename] = digest
        return digest

    # ----- sequences ----------------------------------------------------------------------------

    def add_sequence(
        self,
        name: str,
        *,
        max_age: int,
        manifest_projects: Iterable[str],
        proxy: bool = False,
        mirror: bool = True,
    ) -> IndexSequence:
        """Add a prefix. Its manifest projects answer 404 until a page is published.

        With ``mirror`` off, every project outside the manifest answers 404 too, so the prefix
        offers nothing but its manifest (a resolver then takes the rest from another index).
        """
        if name in self.sequences:
            message = f"the sequence {name!r} already exists"
            raise ValueError(message)
        sequence = IndexSequence(
            name,
            max_age,
            frozenset(str(canonicalize_name(project)) for project in manifest_projects),
            proxy,
            mirror,
        )
        self.sequences[name] = sequence
        return sequence

    def stop(self, name: str) -> None:
        """Make every page and file request under a prefix answer 503."""
        self.sequences[name].stopped = True

    def listing(self, filenames: Iterable[str]) -> list[Listed]:
        """The listing of wheelhouse files, with the digests of their bytes."""
        return [Listed(filename, self.digest(filename)) for filename in filenames]

    def publish(self, name: str, project: str, filenames: Sequence[str]) -> None:
        """Replace one project page of a sequence, then read it back over HTTP.

        The body is swapped under a lock, so a request sees the whole old page or the whole new
        one. The call returns only after a direct GET of that page at the sequence's own prefix
        shows the expected filenames and hashes (and nothing else).
        """
        canonical = str(canonicalize_name(project))
        sequence = self.sequences[name]
        if canonical not in sequence.manifest_projects:
            message = f"{project!r} is not a manifest project of {name!r}"
            raise ValueError(message)
        expected = self.listing(filenames)
        with self.lock:
            if expected:
                sequence.pages[canonical] = page_body(expected)
            else:
                sequence.pages.pop(canonical, None)
        self.check_page(name, canonical, expected)

    def check_page(self, name: str, project: str, expected: Sequence[Listed]) -> None:
        """Require a direct GET of a page to offer exactly the expected links (404 for none).

        The page is read with an HTML parser, so an anchor in a comment is no link. The set of
        anchors must equal the expected one exactly: each file's target and hash, no anchor more,
        and none without its hash.
        """
        status, _headers, body = self.fetch(name, project)
        if not expected:
            assert status == 404, f"{name}/{project}: expected no page, the index answered {status}"
            return
        assert status == 200, f"{name}/{project}: the index answered {status}"
        links = sorted((link.target, link.sha256 or "") for link in page_links(body))
        wanted = sorted((f"../files/{item.filename}", item.sha256) for item in expected)
        assert links == wanted, f"{name}/{project} offers the links {links}, expected {wanted}"

    def fetch(
        self, name: str, project: str, headers: Mapping[str, str] | None = None
    ) -> tuple[int, Mapping[str, str], bytes]:
        """Read a page directly over HTTP, within one deadline, marked as the test's own request.

        The client stops at the end of the body and the handler logs the read after it has sent
        it, so the call then waits, within the same deadline, for the log entry of this read alone
        (the token it sent): the read is in the log before the caller can take a mark.

        Raises:
            TimeoutError: When the read or its log entry did not come within the deadline.

        """
        deadline = time.monotonic() + DIRECT_TIMEOUT_SECONDS
        url = f"{self.url}/{name}/{project}/"
        token = uuid.uuid4().hex
        late = f"{url} did not finish within {DIRECT_TIMEOUT_SECONDS} s"
        try:
            answer = http_get(
                url, {**(headers or {}), DIRECT_HEADER: token}, deadline - time.monotonic()
            )
        except TimeoutError as error:
            raise TimeoutError(late) from error
        log = self.sequences[name].log
        with self._finished:
            logged = self._finished.wait_for(
                lambda: any(entry.token == token for entry in reversed(log)),
                timeout=deadline - time.monotonic(),
            )
        if not logged:
            raise TimeoutError(late)
        return answer

    # ----- the log ------------------------------------------------------------------------------

    def record(
        self, sequence: IndexSequence | None, handler: _Handler, kind: str, outcome: Outcome
    ) -> None:
        """Add one request to its sequence's log, or to the server-level record if it has none."""
        entry = LoggedRequest(
            sequence=sequence.name if sequence is not None else "",
            method=handler.command or "",
            path=handler.path,
            kind=kind,
            conditional="If-None-Match" in handler.headers,
            status=outcome.status,
            sent=outcome.sent,
            time=time.monotonic(),
            project=outcome.project,
            filename=outcome.filename,
            direct=DIRECT_HEADER in handler.headers,
            upstream=outcome.upstream,
            complete=outcome.complete,
            began=getattr(handler, "began", 0.0),
            upstream_seconds=outcome.upstream_seconds,
            token=handler.headers.get(DIRECT_HEADER, ""),
        )
        with self.lock:
            (sequence.log if sequence is not None else self._unrouted).append(entry)
            if sequence is not None:
                sequence.in_flight.pop(handler, None)
            self._finished.notify_all()

    def arrive(self, sequence: IndexSequence, handler: _Handler) -> None:
        """Note a request of a sequence when it arrives, until its record is added."""
        with self.lock:
            sequence.in_flight[handler] = InFlight(
                handler.command or "", handler.path, handler.began
            )

    def unrouted_requests(self) -> list[LoggedRequest]:
        """The requests that named no known sequence, in order."""
        with self.lock:
            return list(self._unrouted)

    def requests(self, name: str, *, since: int = 0, direct: bool = False) -> list[LoggedRequest]:
        """The requests of a sequence from position ``since``, the test's direct reads left out."""
        with self.lock:
            entries = list(self.sequences[name].log[since:])
        return [entry for entry in entries if direct or not entry.direct]

    def settled_requests(
        self, name: str, *, since: int = 0, seconds: float = IN_FLIGHT_SECONDS
    ) -> list[LoggedRequest]:
        """The requests of a sequence from ``since``, once none of them is still being answered.

        A request is in flight from its arrival until its record is added, so a handler that is
        still relaying (and may yet record a 502) is waited for. The wait draws on one deadline,
        and the list is taken under the same lock that saw nothing in flight, so everything a step
        asserts and reports comes from this one snapshot. The test's direct reads are left out.

        Raises:
            AssertionError: When a request of the sequence is still in flight after ``seconds``.

        """
        sequence = self.sequences[name]
        with self._finished:
            settled = self._finished.wait_for(lambda: not sequence.in_flight, timeout=seconds)
            pending = list(sequence.in_flight.values())
            entries = list(sequence.log[since:])
        assert settled, f"{name}: {len(pending)} request(s) in flight after {seconds} s: {pending}"
        return [entry for entry in entries if not entry.direct]

    def mark(self, name: str) -> int:
        """The position at the end of a sequence's log, to slice what a command asked for."""
        with self.lock:
            return len(self.sequences[name].log)

    # ----- the proxy mode -----------------------------------------------------------------------

    def relay(self, project: str, accept: str) -> Relayed:
        """Fetch PyPI's page of a project now, once, and describe the answer.

        A genuine 404 is relayed as 404. Anything else that is not a valid project page is answered
        502: a transport error, any status but 200 and 404, a media type the simple API does not
        use, and a body that is not a project page. The outcome of the fetch is the text the log
        records, and a failure is never replaced by a later attempt.
        """
        try:
            status, answer, body = http_get(
                f"{self.upstream}/{project}/",
                {"Accept": accept, "User-Agent": "docs-installer-index"},
                UPSTREAM_TIMEOUT_SECONDS,
            )
        except (OSError, http.client.HTTPException) as error:
            return _refused(f"transport error: {type(error).__name__}: {error}")
        content_type = next((v for k, v in answer.items() if k.lower() == "content-type"), "")
        if status == 404:
            return Relayed(404, b"", "text/plain", "404", b"not found upstream\n")
        if status != 200:
            return _refused(f"HTTP {status}")
        problem = _unusable_page(body, content_type)
        if problem:
            return _refused(f"invalid response: {problem}")
        return Relayed(200, body, content_type, "200")


def _refused(outcome: str) -> Relayed:
    """A 502 answer that stands for a failed upstream fetch, with the outcome to log."""
    return Relayed(502, b"", "text/plain", outcome, f"upstream failure: {outcome}\n".encode())


#: The media types of a simple-API project page.
_HTML_TYPES = frozenset(
    {"text/html", "application/vnd.pypi.simple.v1+html", "application/vnd.pypi.simple.latest+html"}
)
_JSON_TYPES = frozenset(
    {"application/vnd.pypi.simple.v1+json", "application/vnd.pypi.simple.latest+json"}
)


def _unusable_json(body: bytes) -> str:
    """Say why a JSON body is not a project page; an empty string means it is one."""
    try:
        parsed = json.loads(body)
    except ValueError as error:
        return f"not JSON: {error}"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("files"), list):
        return "JSON without a files list"
    return ""


def _unusable_page(body: bytes, content_type: str) -> str:
    """Say why a 200 answer is not a project page; an empty string means it is one.

    The media type must be one the simple API serves; an HTML page must hold an anchor and a JSON
    page must be an object with a ``files`` list.
    """
    media = content_type.split(";", maxsplit=1)[0].strip().lower()
    if not body.strip():
        return "empty body"
    if media in _JSON_TYPES:
        return _unusable_json(body)
    if media in _HTML_TYPES:
        try:
            links = page_links(body)
        except UnicodeDecodeError:
            return "HTML that is not text"
        return "" if links else "HTML with no links"
    return f"media type {media or 'missing'!r}"
