"""The self-test of the installer layer's index: its headers, its changes, its refusals, its relays.

The index is the instrument the installer sequences measure with, so it is checked here, in the
default selection and without the wheelhouse: a raw socket with a bounded read, a few fake files
and a local stand-in for PyPI. A sequence that reads a stale page, or a page that never changed,
would otherwise look like an installer's behaviour.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import socket
import threading
import time
from typing import TYPE_CHECKING, Protocol

import pytest

from tests.docs import installer_index
from tests.docs.installer_checks import RELAYED_PAGES, check_relays
from tests.docs.installer_index import (
    DIRECT_HEADER,
    IndexServer,
    Listed,
    entity_tag,
    listed_in,
    page_body,
    read_ranges,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

READ_DEADLINE_SECONDS = 10.0

PROJECT_FILES = {
    "demo-1.0-py3-none-any.whl": b"first wheel",
    "demo-1.1-py3-none-any.whl": b"second wheel, a little longer than the first",
}
MIRROR_FILES = {"other-2.0-py3-none-any.whl": b"mirror wheel"}


def raw_get(
    port: int, path: str, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    """Send one GET over a raw socket and read the whole response, within a deadline.

    Returns:
        The status, the response headers (names lowercased) and the body bytes read.

    """
    deadline = time.monotonic() + READ_DEADLINE_SECONDS
    lines = [f"GET {path} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
    lines += [f"{name}: {value}" for name, value in (headers or {}).items()]
    request = ("\r\n".join(lines) + "\r\n\r\n").encode()
    received = b""
    with socket.create_connection(("127.0.0.1", port), timeout=READ_DEADLINE_SECONDS) as connection:
        connection.sendall(request)
        while time.monotonic() < deadline:
            connection.settimeout(max(deadline - time.monotonic(), 0.1))
            chunk = connection.recv(65536)
            if not chunk:
                break
            received += chunk
        else:
            message = f"no end of response from {path} within {READ_DEADLINE_SECONDS} s"
            raise AssertionError(message)
    head, _, body = received.partition(b"\r\n\r\n")
    status_line, *header_lines = head.decode().split("\r\n")
    parsed = {
        name.lower(): value.strip()
        for name, _, value in (line.partition(":") for line in header_lines)
    }
    return int(status_line.split()[1]), parsed, body


@pytest.fixture
def index(tmp_path: Path) -> Iterator[IndexServer]:
    """An index over fake files, with one sequence of ``max-age`` 600 and one manifest project."""
    staged = tmp_path / "staged"
    mirror = tmp_path / "mirror"
    staged.mkdir()
    mirror.mkdir()
    for name, content in PROJECT_FILES.items():
        (staged / name).write_bytes(content)
    for name, content in MIRROR_FILES.items():
        (mirror / name).write_bytes(content)
    server = IndexServer(staged, mirror)
    server.add_sequence("seq", max_age=600, manifest_projects=["demo"])
    server.start()
    try:
        yield server
    finally:
        server.close()


def test_a_conditional_request_for_an_unchanged_page_gets_304_without_a_body(
    index: IndexServer,
) -> None:
    """The current tag in ``If-None-Match`` gets 304 with the tag and the lifetime, no body."""
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    status, headers, body = raw_get(index.port, "/seq/demo/")
    assert status == 200
    tag = headers["etag"]
    assert tag == entity_tag(body)
    assert headers["cache-control"] == "max-age=600, public"
    status, headers, body = raw_get(index.port, "/seq/demo/", {"If-None-Match": tag})
    assert (status, len(body)) == (304, 0)
    assert headers["etag"] == tag
    assert headers["cache-control"] == "max-age=600, public"
    assert "content-length" not in headers


def test_a_changed_page_answers_the_old_tag_with_200_the_new_body_and_the_new_tag(
    index: IndexServer,
) -> None:
    """After a publication the old tag no longer matches; the new tag is the body's SHA-256."""
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    old_tag = raw_get(index.port, "/seq/demo/")[1]["etag"]
    index.publish("seq", "demo", list(PROJECT_FILES))
    status, headers, body = raw_get(index.port, "/seq/demo/", {"If-None-Match": old_tag})
    assert status == 200
    assert [item.filename for item in listed_in(body)] == sorted(PROJECT_FILES)
    computed = f'"{hashlib.sha256(body).hexdigest()}"'
    assert headers["etag"] == computed != old_tag
    status, _headers, empty = raw_get(index.port, "/seq/demo/", {"If-None-Match": computed})
    assert (status, empty) == (304, b"")


def test_a_manifest_project_without_a_page_is_404_and_a_mirror_project_is_listed(
    index: IndexServer,
) -> None:
    """A manifest project answers 404 until published; every other project is the mirror's page."""
    assert raw_get(index.port, "/seq/demo/")[0] == 404
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    assert raw_get(index.port, "/seq/demo/")[0] == 200
    index.publish("seq", "demo", [])
    assert raw_get(index.port, "/seq/demo/")[0] == 404
    status, headers, body = raw_get(index.port, "/seq/other/")
    assert status == 200
    assert listed_in(body) == [Listed("other-2.0-py3-none-any.whl", _sha(MIRROR_FILES))]
    assert headers["cache-control"] == "max-age=600, public"
    assert raw_get(index.port, "/seq/unknown-project/")[0] == 404
    assert raw_get(index.port, "/nosuch/demo/")[0] == 404


def _sha(files: dict[str, bytes]) -> str:
    return hashlib.sha256(next(iter(files.values()))).hexdigest()


def _install_page(index: IndexServer, body: str) -> None:
    """Replace the page of ``demo`` under ``seq`` with raw text, as a faulty publication would."""
    index.sequences["seq"].pages["demo"] = body.encode()


def _anchor(filename: str, digest: str | None = None) -> str:
    fragment = f"#sha256={digest}" if digest else ""
    return f'<a href="../files/{filename}{fragment}">{filename}</a><br/>'


def test_the_page_check_reads_anchors_not_text_so_a_commented_link_is_not_a_listing(
    index: IndexServer,
) -> None:
    """An anchor inside an HTML comment is no link to an installer, so it cannot satisfy a check."""
    name = "demo-1.0-py3-none-any.whl"
    expected = index.listing([name])
    index.publish("seq", "demo", [name])
    commented = (
        f"<!DOCTYPE html><html><body><!-- {_anchor(name, expected[0].sha256)} --></body></html>"
    )
    _install_page(index, commented)
    with pytest.raises(AssertionError, match="offers the links"):
        index.check_page("seq", "demo", expected)


def test_the_page_check_requires_the_exact_set_of_links_each_with_its_hash(
    index: IndexServer,
) -> None:
    """An extra link, an unhashed link and a link with another hash each fail the check."""
    names = list(PROJECT_FILES)
    expected = index.listing(names[:1])
    index.publish("seq", "demo", names[:1])
    good = _anchor(names[0], expected[0].sha256)
    for extra in (_anchor(names[1]), _anchor(names[1], "0" * 64)):
        _install_page(index, f"<html><body>{good}{extra}</body></html>")
        with pytest.raises(AssertionError, match="offers the links"):
            index.check_page("seq", "demo", expected)
    _install_page(index, f"<html><body>{_anchor(names[0])}</body></html>")
    with pytest.raises(AssertionError, match="offers the links"):
        index.check_page("seq", "demo", expected)
    _install_page(index, f"<html><body>{good}</body></html>")
    index.check_page("seq", "demo", expected)


def test_every_page_answer_carries_the_cache_headers_and_a_refusal_says_no_store(
    index: IndexServer,
) -> None:
    """200, 304 and 404 page answers carry the lifetime and a tag; a stopped prefix is no-store."""
    lifetime = "max-age=600, public"
    missing = raw_get(index.port, "/seq/demo/")
    assert missing[0] == 404
    assert missing[1]["cache-control"] == lifetime
    assert missing[1]["etag"] == entity_tag(missing[2])
    assert raw_get(index.port, "/seq/unknown-project/")[1]["cache-control"] == lifetime
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    tag = raw_get(index.port, "/seq/demo/")[1]["etag"]
    assert raw_get(index.port, "/seq/demo/", {"If-None-Match": tag})[1]["cache-control"] == lifetime
    index.stop("seq")
    stopped = raw_get(index.port, "/seq/demo/")
    assert stopped[0] == 503
    assert stopped[1]["cache-control"] == "no-store"


def test_a_request_for_an_unknown_prefix_is_recorded_at_the_server_level(
    index: IndexServer,
) -> None:
    """The answer is 404 and the request is kept, with its path and status, apart from a prefix."""
    assert raw_get(index.port, "/nosuch/demo/")[0] == 404
    assert raw_get(index.port, "/")[0] == 404
    seen = index.unrouted_requests()
    assert [(r.sequence, r.method, r.path, r.kind, r.status) for r in seen] == [
        ("", "GET", "/nosuch/demo/", "other", 404),
        ("", "GET", "/", "other", 404),
    ]


def test_every_link_carries_its_hash_and_the_file_is_served_under_the_prefix(
    index: IndexServer,
) -> None:
    """The page links ``../files/<name>#sha256=<digest>``; the file at that path has that digest."""
    index.publish("seq", "demo", list(PROJECT_FILES))
    _status, _headers, page = raw_get(index.port, "/seq/demo/")
    for item in listed_in(page):
        assert f'href="../files/{item.filename}#sha256={item.sha256}"' in page.decode()
        status, headers, content = raw_get(index.port, f"/seq/files/{item.filename}")
        assert status == 200
        assert hashlib.sha256(content).hexdigest() == item.sha256
        assert int(headers["content-length"]) == len(content)
    assert raw_get(index.port, "/seq/files/missing.whl")[0] == 404


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-3", b"seco"),
        ("bytes=-4", b"irst"),
        ("bytes=7-", b"wheel, a little longer than the first"),
        ("bytes=0-0,5-6", PROJECT_FILES["demo-1.1-py3-none-any.whl"]),
        ("lines=1-2", PROJECT_FILES["demo-1.1-py3-none-any.whl"]),
    ],
)
def test_a_range_request_is_answered_with_the_requested_bytes_or_the_whole_file(
    index: IndexServer, header: str, expected: bytes
) -> None:
    """A single range gets 206 with ``Content-Range``; anything else gets the whole body."""
    name = "demo-1.1-py3-none-any.whl"
    index.publish("seq", "demo", [name])
    status, headers, body = raw_get(index.port, f"/seq/files/{name}", {"Range": header})
    assert body == expected
    assert status == (206 if len(expected) != len(PROJECT_FILES[name]) else 200)
    if status == 206:
        assert headers["content-range"].endswith(f"/{len(PROJECT_FILES[name])}")


def test_range_offsets_are_resolved_against_the_file_size() -> None:
    """Suffix, bounded and open ranges resolve to inclusive offsets; unsatisfiable ones to None."""
    assert read_ranges("bytes=-4", 10) == (6, 9)
    assert read_ranges("bytes=2-5", 10) == (2, 5)
    assert read_ranges("bytes=2-", 10) == (2, 9)
    assert read_ranges("bytes=2-50", 10) == (2, 9)
    assert read_ranges("bytes=20-30", 10) is None
    assert read_ranges("bytes=-", 10) is None
    assert read_ranges("", 10) is None


def test_a_stopped_sequence_answers_503_to_every_page_and_file_request(index: IndexServer) -> None:
    """Stopping a sequence refuses its pages and files and leaves another prefix alone."""
    index.add_sequence("other-seq", max_age=0, manifest_projects=["demo"])
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    index.publish("other-seq", "demo", ["demo-1.0-py3-none-any.whl"])
    index.stop("seq")
    assert raw_get(index.port, "/seq/demo/")[0] == 503
    assert raw_get(index.port, "/seq/other/")[0] == 503
    assert raw_get(index.port, "/seq/files/demo-1.0-py3-none-any.whl")[0] == 503
    assert raw_get(index.port, "/other-seq/demo/")[0] == 200


def test_a_sequence_without_the_mirror_offers_only_its_manifest(index: IndexServer) -> None:
    """With the mirror off, a project outside the manifest answers 404 under that prefix only."""
    index.add_sequence("bare", max_age=0, manifest_projects=["demo"], mirror=False)
    index.publish("bare", "demo", ["demo-1.0-py3-none-any.whl"])
    assert raw_get(index.port, "/bare/demo/")[0] == 200
    assert raw_get(index.port, "/bare/other/")[0] == 404
    assert raw_get(index.port, "/seq/other/")[0] == 200


def test_a_publication_is_seen_whole_and_only_by_its_own_sequence(index: IndexServer) -> None:
    """Two sequences hold their own pages for one project; neither sees the other's."""
    index.add_sequence("second", max_age=0, manifest_projects=["demo"])
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    index.publish("second", "demo", list(PROJECT_FILES))
    assert [item.filename for item in listed_in(raw_get(index.port, "/seq/demo/")[2])] == [
        "demo-1.0-py3-none-any.whl"
    ]
    assert len(listed_in(raw_get(index.port, "/second/demo/")[2])) == 2
    assert raw_get(index.port, "/second/demo/")[1]["cache-control"] == "max-age=0, public"


def test_publish_refuses_a_file_that_is_not_in_the_wheelhouse_and_a_non_manifest_project(
    index: IndexServer,
) -> None:
    """A page cannot list a file the wheelhouse lacks, and only manifest projects are published."""
    with pytest.raises(FileNotFoundError):
        index.publish("seq", "demo", ["demo-9.9-py3-none-any.whl"])
    with pytest.raises(ValueError, match="not a manifest project"):
        index.publish("seq", "other", ["other-2.0-py3-none-any.whl"])
    assert raw_get(index.port, "/seq/demo/")[0] == 404, "a refused publication changed nothing"


def test_publish_returns_only_after_the_page_reads_back_as_published(
    index: IndexServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read-back compares filenames and hashes: a page that differs fails the publication."""
    real = IndexServer.fetch

    def stale(
        self: IndexServer, name: str, project: str, headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        status, answer, _body = real(self, name, project, headers)
        return status, answer, page_body([Listed("demo-1.0-py3-none-any.whl", "0" * 64)])

    monkeypatch.setattr(IndexServer, "fetch", stale)
    with pytest.raises(AssertionError, match="offers the links"):
        index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])


def test_the_log_records_each_request_and_marks_the_tests_own_reads(index: IndexServer) -> None:
    """Sequence, method, path, kind, conditional flag, status, bytes, time; direct reads apart."""
    index.publish("seq", "demo", ["demo-1.0-py3-none-any.whl"])
    mark = index.mark("seq")
    tag = raw_get(index.port, "/seq/demo/")[1]["etag"]
    raw_get(index.port, "/seq/demo/", {"If-None-Match": tag})
    raw_get(index.port, "/seq/files/demo-1.0-py3-none-any.whl")
    raw_get(index.port, "/seq/demo/", {DIRECT_HEADER: "1"})
    seen = index.requests("seq", since=mark)
    assert [(r.method, r.kind, r.conditional, r.status) for r in seen] == [
        ("GET", "page", False, 200),
        ("GET", "page", True, 304),
        ("GET", "file", False, 200),
    ]
    assert [r.sent for r in seen] == [
        len(page_body(index.listing(["demo-1.0-py3-none-any.whl"]))),
        0,
        len(PROJECT_FILES["demo-1.0-py3-none-any.whl"]),
    ]
    assert all(r.sequence == "seq" and r.path for r in seen)
    assert [r.time for r in seen] == sorted(r.time for r in seen)
    assert [r.project for r in seen[:2]] == ["demo", "demo"]
    assert seen[2].filename == "demo-1.0-py3-none-any.whl"
    assert len(index.requests("seq", since=mark, direct=True)) == len(seen) + 1


def test_a_client_that_sends_no_request_line_cannot_hold_the_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the index joins its handler threads; an idle connection ends by its timeout."""
    monkeypatch.setattr(installer_index._Handler, "timeout", 1.0)
    server = IndexServer(tmp_path, None)
    server.start()
    port = server.port
    with socket.create_connection(("127.0.0.1", port), timeout=5) as idle:
        deadline = time.monotonic() + READ_DEADLINE_SECONDS
        while not any("process_request_thread" in thread.name for thread in threading.enumerate()):
            assert time.monotonic() < deadline, "no handler thread took the connection"
            time.sleep(0.05)
        started = time.monotonic()
        server.close()
        assert time.monotonic() - started < 10.0
        idle.settimeout(5)
        assert idle.recv(1) == b"", "the handler closed the idle connection"
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()


def test_the_server_is_stopped_only_if_serving_started_and_its_socket_is_always_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start that failed before serving leaves a bound socket; closing must not wait."""
    never = IndexServer(tmp_path, None)
    never.close()
    server = IndexServer(tmp_path, None)

    def refuse(self: threading.Thread) -> None:
        message = "no thread for the serving loop"
        raise RuntimeError(message)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", refuse)
        with pytest.raises(RuntimeError, match="no thread"):
            server.start()
    port = server.port
    started = time.monotonic()
    server.close()
    assert time.monotonic() - started < 10.0
    server.close()
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()


def _trickle_server(stop: threading.Event) -> tuple[socket.socket, int]:
    """A server that answers with headers and then one body byte every 0.1 s, until told to stop."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)

    def serve() -> None:
        listener.settimeout(0.2)
        while not stop.is_set():
            try:
                connection, _address = listener.accept()
            except OSError:
                continue
            with connection:
                try:
                    connection.recv(4096)
                    connection.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 100000\r\n\r\n")
                    while not stop.is_set():
                        connection.sendall(b"x")
                        time.sleep(0.1)
                except OSError:
                    continue

    threading.Thread(target=serve, daemon=True).start()
    return listener, int(listener.getsockname()[1])


def test_a_read_has_one_deadline_for_the_whole_operation_however_slowly_bytes_arrive() -> None:
    """A body that trickles in forever fails at the deadline, not after each byte's own timeout."""
    stop = threading.Event()
    listener, port = _trickle_server(stop)
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="did not finish"):
            installer_index.http_get(f"http://127.0.0.1:{port}/slow/", {}, 1.0)
        assert time.monotonic() - started < 5.0
    finally:
        stop.set()
        listener.close()


def test_a_client_that_trickles_its_request_is_cut_off_at_the_connection_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes that keep arriving inside the inactivity timeout do not extend a connection's life."""
    monkeypatch.setattr(installer_index, "CONNECTION_DEADLINE_SECONDS", 1.0)
    server = IndexServer(tmp_path, None)
    server.start()
    try:
        with socket.create_connection(("127.0.0.1", server.port), timeout=5) as client:
            started = time.monotonic()
            client.settimeout(0.1)
            ended = False
            while time.monotonic() - started < 6.0 and not ended:
                try:
                    client.sendall(b"G")
                    ended = client.recv(1) == b""
                except TimeoutError:
                    pass
                except OSError:
                    ended = True
                time.sleep(0.1)
            assert ended, "the connection was still open after the deadline"
            assert time.monotonic() - started < 4.0
    finally:
        server.close()


class _HandlerSource(Protocol):
    """What the readiness wait asks of a server: the handler threads it is running."""

    def handler_threads(self) -> list[threading.Thread]:
        """The handler threads that are running now."""


def _wait_for_handlers(
    server: _HandlerSource,
    seconds: float = READ_DEADLINE_SECONDS,
    *,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
) -> list[threading.Thread]:
    """The handler threads of a server once there is one, failing if none starts in ``seconds``.

    The clock and the pause are parameters so that the deadline arithmetic can be run on a clock
    the case controls.
    """
    deadline = clock() + seconds
    while not (found := server.handler_threads()):
        assert clock() < deadline, f"no handler thread took the connection in {seconds} s"
        pause(0.05)
    return list(found)


class _NoHandlers:
    """A handler source with none, which fails the case if polled more than ``limit`` times."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.polls = 0

    def handler_threads(self) -> list[threading.Thread]:
        """Count the poll, fail past the limit, and report no handler."""
        self.polls += 1
        assert self.polls <= self.limit, f"the wait polled {self.polls} times past its deadline"
        return []


def test_the_wait_for_a_handler_thread_is_bounded_on_a_clock_the_case_controls() -> None:
    """With no handler the wait fails when its deadline is reached on the scripted clock.

    The clock moves only by the pauses the wait asks for, and the source fails the case past a
    fixed number of polls, so a wait that ignored its deadline fails here instead of hanging.
    """
    now = [100.0]

    def pause(seconds: float) -> None:
        now[0] += seconds

    source = _NoHandlers(limit=50)
    with pytest.raises(AssertionError, match=r"no handler thread took the connection in 0\.3 s"):
        _wait_for_handlers(source, 0.3, clock=lambda: now[0], pause=pause)
    assert 0.3 <= now[0] - 100.0 < 0.3 + 0.05 + 1e-9, "the wait did not stop at its deadline"
    assert source.polls == round((now[0] - 100.0) / 0.05) + 1


def test_closing_the_index_closes_open_connections_and_a_stuck_handler_fails_the_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle connection is closed at shutdown; a handler that cannot be woken fails the join.

    The thread handles are kept from before the close, because the index forgets its handlers when
    it closes: what survives is read from the threads themselves, after the stuck one is released.
    """
    server = IndexServer(tmp_path, None)
    server.start()
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as idle:
        idle_handlers = _wait_for_handlers(server)
        started = time.monotonic()
        server.close()
        assert time.monotonic() - started < 10.0
        idle.settimeout(5)
        assert idle.recv(1) == b""
    assert [t for t in idle_handlers if t.is_alive()] == []

    release = threading.Event()
    monkeypatch.setattr(installer_index, "HANDLER_JOIN_SECONDS", 1.0)
    monkeypatch.setattr(installer_index._Handler, "handle", lambda _self: release.wait(30))
    stuck = IndexServer(tmp_path, None)
    stuck.start()
    stuck_handlers: list[threading.Thread] = []
    try:
        with socket.create_connection(("127.0.0.1", stuck.port), timeout=5):
            stuck_handlers = _wait_for_handlers(stuck)
            with pytest.raises(RuntimeError, match="handler thread"):
                stuck.close()
            assert not stuck.handler_threads(), "the index forgets its handlers once closed"
            assert [t for t in stuck_handlers if t.is_alive()], "the survivor is not seen"
    finally:
        release.set()
        for thread in stuck_handlers:
            thread.join(10)
    assert [t for t in stuck_handlers if t.is_alive()] == []


# ----- the proxy mode ---------------------------------------------------------------------------

#: A valid project page of one anchor and a few kilobytes of padding: several writes of the chunk
#: size the accounting case sets, and nothing that could take long to read or validate.
PADDED_PAGE = (
    b"<!DOCTYPE html><html><body>" + b'<a href="x">x</a>' + b" " * 4000 + b"</body></html>"
)


_SIMPLE_JSON = "application/vnd.pypi.simple.v1+json"
_ANCHOR_PAGE = b'<html><body><a href="https://files.example/good-1.0.whl">g</a></body></html>'

#: What the stand-in answers per project: status, body, media type.
UPSTREAM_PAGES = {
    "good": (200, _ANCHOR_PAGE, "text/html"),
    "sentence-transformers": (200, _ANCHOR_PAGE, "text/html"),
    "httpx": (200, _ANCHOR_PAGE, "text/html"),
    "goodjson": (200, b'{"name": "goodjson", "files": []}', _SIMPLE_JSON),
    "padded": (200, PADDED_PAGE, "text/html"),
    "empty": (200, b"  ", "text/html"),
    "broken": (500, b"oops", "text/html"),
    "errordoc": (200, b"<html><body><h1>Error 1015</h1>Rate limited</body></html>", "text/html"),
    "plaintext": (200, b"<html><a href='x'>maintenance</a></html>", "text/plain"),
    "wrongjson": (200, b'{"files": "wrong"}', _SIMPLE_JSON),
    "notjson": (200, b"<html><a href='x'>x</a></html>", _SIMPLE_JSON),
}

#: How long the stand-in takes over the first request for ``slowfirst``.
SLOW_FIRST_SECONDS = 1.5


class _UpstreamServer(http.server.ThreadingHTTPServer):
    """The server of one stand-in for PyPI. It keeps the request counts of its own fixture.

    A count that outlived its fixture would make the next case's first request its second.
    ``slow_claimed`` is set when the request that got the slow answer of ``slowfirst`` has it.
    """

    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, _Upstream)
        self.calls: dict[str, int] = {}
        self.slow_claimed = threading.Event()
        self._counting = threading.Lock()

    def count(self, project: str) -> int:
        """Record one request for a project and return how many this server has had for it."""
        with self._counting:
            self.calls[project] = self.calls.get(project, 0) + 1
            return self.calls[project]


class _Upstream(http.server.BaseHTTPRequestHandler):
    """A stand-in for PyPI: good pages, a 404, failures, bad documents and a very large page."""

    server: _UpstreamServer

    def do_GET(self) -> None:
        project = self.path.rstrip("/").rsplit("/", 1)[-1]
        calls = self.server.count(project)
        if project == "slowfirst" and calls == 1:
            self.server.slow_claimed.set()
            time.sleep(SLOW_FIRST_SECONDS)
        if project == "flaky":
            self._reply(
                *((503, b"try later", "text/html") if calls == 1 else UPSTREAM_PAGES["good"])
            )
        else:
            page = UPSTREAM_PAGES["good"] if project == "slowfirst" else UPSTREAM_PAGES.get(project)
            self._reply(*(page or (404, b"no", "text/html")))

    def _reply(self, status: int, body: bytes, content_type: str = "text/html") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Stay quiet."""


@contextlib.contextmanager
def _running_stand_in() -> Iterator[_UpstreamServer]:
    """Serve one stand-in for PyPI on a loopback port, and stop it and close its socket after."""
    upstream = _UpstreamServer(("127.0.0.1", 0))
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        yield upstream
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(10)


@pytest.fixture
def stand_in() -> Iterator[_UpstreamServer]:
    """A stand-in for PyPI of this case alone, with request counts of its own."""
    with _running_stand_in() as upstream:
        yield upstream


@pytest.fixture
def proxied(tmp_path: Path, stand_in: _UpstreamServer) -> Iterator[IndexServer]:
    """An index with a proxy-mode sequence in front of the case's stand-in for PyPI."""
    staged = tmp_path / "staged"
    staged.mkdir()
    for name, content in PROJECT_FILES.items():
        (staged / name).write_bytes(content)
    server = IndexServer(staged, None, f"http://127.0.0.1:{stand_in.server_address[1]}/simple")
    server.add_sequence("px", max_age=0, manifest_projects=["demo"], proxy=True)
    server.start()
    try:
        yield server
    finally:
        server.close()


def test_each_stand_in_counts_its_own_requests_so_a_first_request_is_first_in_every_case() -> None:
    """Two stand-ins in one interpreter each answer their first ``flaky`` request with a 503."""
    answers = []
    for _ in range(2):
        with _running_stand_in() as upstream:
            port = upstream.server_address[1]
            first = raw_get(port, "/simple/flaky/")[0]
            second = raw_get(port, "/simple/flaky/")[0]
            answers.append((first, second, dict(upstream.calls)))
    assert answers == [(503, 200, {"flaky": 2}), (503, 200, {"flaky": 2})]


def _closed_port() -> int:
    """A loopback port that was just bound by this test and closed: nothing answers on it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_the_relay_ignores_the_proxy_settings_of_the_host(
    proxied: IndexServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A proxy named in the environment is not used, so the stand-in is reached directly."""
    dead = f"http://127.0.0.1:{_closed_port()}"
    for name in (
        "http_proxy",
        "HTTP_PROXY",
        "https_proxy",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        monkeypatch.setenv(name, dead)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    assert raw_get(proxied.port, "/px/good/")[0] == 200
    assert proxied.requests("px")[-1].upstream == "200"


def test_the_proxy_relays_a_page_a_404_and_refuses_every_other_failure_with_502(
    proxied: IndexServer,
) -> None:
    """A good page and a genuine 404 pass; a 500, an empty page and a refused connection do not."""
    proxied.publish("px", "demo", ["demo-1.0-py3-none-any.whl"])
    mark = proxied.mark("px")
    assert raw_get(proxied.port, "/px/good/")[0] == 200
    assert raw_get(proxied.port, "/px/missing/")[0] == 404
    broken = raw_get(proxied.port, "/px/broken/")
    assert broken[0] == 502
    assert broken[1]["cache-control"] == "no-store"
    assert raw_get(proxied.port, "/px/empty/")[0] == 502
    assert raw_get(proxied.port, "/px/demo/")[0] == 200
    seen = {r.project: r for r in proxied.requests("px", since=mark)}
    assert seen["good"].upstream == "200"
    assert seen["missing"].upstream == "404"
    assert seen["broken"].upstream == "HTTP 500"
    assert seen["empty"].upstream == "invalid response: empty body"
    assert seen["demo"].upstream == "", "a manifest project is never relayed"
    assert all(request.complete for request in seen.values())
    proxied.upstream = f"http://127.0.0.1:{_closed_port()}/simple"
    assert raw_get(proxied.port, "/px/good/")[0] == 502
    assert proxied.requests("px")[-1].upstream.startswith("transport error")


@pytest.mark.parametrize(
    ("project", "reason"),
    [
        ("errordoc", "no links"),
        ("plaintext", "media type"),
        ("wrongjson", "files list"),
        ("notjson", "not JSON"),
        ("empty", "empty body"),
    ],
)
def test_the_proxy_refuses_a_200_that_is_not_a_project_page(
    proxied: IndexServer, project: str, reason: str
) -> None:
    """A status of 200 with an error document, a wrong media type or a wrong structure is a 502."""
    answer = raw_get(proxied.port, f"/px/{project}/")
    assert answer[0] == 502
    assert answer[1]["cache-control"] == "no-store"
    logged = [r for r in proxied.requests("px") if r.project == project]
    assert logged[-1].upstream.startswith("invalid response:")
    assert reason in logged[-1].upstream


def test_an_upstream_failure_is_never_replaced_by_a_later_success(
    proxied: IndexServer, stand_in: _UpstreamServer
) -> None:
    """A 503 is answered 502 and logged as it was; the next good answer does not undo it."""
    assert raw_get(proxied.port, "/px/flaky/")[0] == 502
    failed = [r for r in proxied.requests("px") if r.project == "flaky"]
    assert [(r.status, r.upstream) for r in failed] == [(502, "HTTP 503")]
    assert stand_in.calls["flaky"] == 1, "the failed fetch was retried"
    assert raw_get(proxied.port, "/px/flaky/")[0] == 200
    assert raw_get(proxied.port, "/px/goodjson/")[0] == 200


def _retry_after_a_read_timeout(
    proxied: IndexServer,
    stand_in: _UpstreamServer,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pause_original: float,
) -> None:
    """Abandon a request that the slow upstream has claimed, ask again, and check both records.

    The retry is sent only once the stand-in says that the original request has the slow answer,
    since a request that reaches the stand-in first gets it, whatever order they reached the index
    in. ``pause_original`` holds the original handler, after it registered and before it asks the
    upstream, for that many seconds, so the retry would reach the stand-in first if it were sent
    after a fixed time.
    """
    resume = threading.Event()
    held: list[bool] = []
    if pause_original:
        real = proxied.relay

        def delayed(project: str, accept: str) -> installer_index.Relayed:
            if project == "slowfirst" and not held:
                held.append(True)
                resume.wait()
            return real(project, accept)

        monkeypatch.setattr(proxied, "relay", delayed)
    timer = threading.Timer(pause_original, resume.set)
    timer.start()
    try:
        with socket.create_connection(("127.0.0.1", proxied.port), timeout=5) as abandoned:
            abandoned.sendall(
                b"GET /px/slowfirst/ HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
            )
            assert stand_in.slow_claimed.wait(READ_DEADLINE_SECONDS), (
                "the original request never reached the stand-in"
            )
            abandoned.settimeout(0.3)
            with pytest.raises(TimeoutError):
                abandoned.recv(100)
        assert raw_get(proxied.port, "/px/slowfirst/")[0] == 200
    finally:
        timer.cancel()
        timer.join()
        resume.set()
    deadline = time.monotonic() + READ_DEADLINE_SECONDS
    while len([r for r in proxied.requests("px") if r.project == "slowfirst"]) < 2:
        assert time.monotonic() < deadline, "the abandoned request was never logged"
        time.sleep(0.05)
    first, second = sorted(
        (r for r in proxied.requests("px") if r.project == "slowfirst"), key=lambda r: r.began
    )
    assert (first.status, first.upstream) == (200, "200")
    assert first.upstream_seconds >= SLOW_FIRST_SECONDS - 0.2
    assert (second.status, second.upstream, second.complete) == (200, "200", True)
    assert second.sent > 0
    assert first.began < second.began, "the abandoned request is the first one"


def test_a_client_that_times_out_on_a_slow_upstream_and_asks_again_is_answered_and_logged_twice(
    proxied: IndexServer, stand_in: _UpstreamServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The abandoned request is logged when its relay ends, and the retry is answered in full.

    This is what pip's read timeout does to a slow upstream answer: the first connection is closed
    by the client before the relay can write, and the second asks again and reads the page. Whether
    the first write fails depends on the client's TCP stack, so the number of failed writes is not
    asserted here: the cut record itself is checked with an injected failure in a later case.
    """
    _retry_after_a_read_timeout(proxied, stand_in, monkeypatch, pause_original=0.0)


def test_a_retry_waits_for_the_original_request_to_claim_the_slow_answer_before_it_is_sent(
    proxied: IndexServer, stand_in: _UpstreamServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handler that reaches the upstream late does not turn the retry into the slow request.

    The original handler is held before it asks the upstream, for longer than the client waits
    before it gives up. A retry sent on a timer would reach the stand-in first and be the one to
    get the slow answer, and the original, first at the index, would show no wait upstream.
    """
    _retry_after_a_read_timeout(proxied, stand_in, monkeypatch, pause_original=0.6)


def test_a_relayed_page_is_the_upstream_body_with_the_sequence_cache_headers(
    proxied: IndexServer,
) -> None:
    """The body is PyPI's, byte for byte; the cache headers are the sequence's own."""
    status, headers, body = raw_get(proxied.port, "/px/good/")
    assert status == 200
    assert b"https://files.example/good-1.0.whl" in body
    assert headers["etag"] == entity_tag(body)
    assert headers["cache-control"] == "max-age=0, public"


class _ShortStream:
    """A stream that takes bytes until a limit and then fails, as a closed connection does."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.taken = 0

    def write(self, chunk: bytes) -> int:
        if self.taken + len(chunk) > self.limit:
            raise BrokenPipeError
        self.taken += len(chunk)
        return len(chunk)

    def flush(self) -> None:
        """Nothing is buffered."""


def test_the_byte_count_is_the_bytes_of_the_writes_that_completed() -> None:
    """A write that fails part way leaves the count at the completed writes, and marks it cut."""
    body = b"x" * 1000
    cut = installer_index.Outcome()
    stream = _ShortStream(limit=450)
    with pytest.raises(BrokenPipeError):
        installer_index.write_counted(stream, body, cut, chunk_size=100)
    assert (cut.sent, stream.taken) == (400, 400)
    whole = installer_index.Outcome()
    installer_index.write_counted(_ShortStream(limit=1000), body, whole, chunk_size=100)
    assert whole.sent == 1000


def test_a_write_that_fails_is_logged_as_an_incomplete_send_with_the_completed_bytes(
    proxied: IndexServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handler records ``complete`` false and the bytes written before the failure."""
    assert len(PADDED_PAGE) < 16 * 1024, "a page this large puts the read deadline in play"
    monkeypatch.setattr(installer_index, "WRITE_CHUNK_BYTES", 1000)
    real = installer_index.write_counted

    def failing(stream: object, body: bytes, outcome: object, chunk_size: int) -> None:
        del stream
        real(_ShortStream(limit=2500), body, outcome, chunk_size)

    monkeypatch.setattr(installer_index, "write_counted", failing)
    raw_get(proxied.port, "/px/padded/")
    cut = [r for r in proxied.requests("px") if r.project == "padded"][-1]
    assert cut.upstream == "200"
    assert (cut.complete, cut.sent) == (False, 2000)


class _CountingCondition(threading.Condition):
    """A condition that counts a wait and raises at once, so a wait fails and never blocks."""

    def __init__(self, lock: threading.Lock) -> None:
        super().__init__(lock)
        self.waits = 0

    def wait(self, timeout: float | None = None) -> bool:
        """Count the wait and raise on entry, whatever the timeout."""
        del timeout
        self.waits += 1
        message = "the wait waited although nothing was in flight"
        raise AssertionError(message)


def test_a_wait_with_nothing_in_flight_never_waits_whatever_the_caller_took(
    proxied: IndexServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every handler finished the snapshot needs no wait, and holds the log from the mark.

    The condition is instrumented and the case asserts that it was never waited on, which holds
    however long the caller takes to ask.
    """
    counting = _CountingCondition(proxied.lock)
    monkeypatch.setattr(proxied, "_finished", counting)
    mark = proxied.mark("px")
    assert raw_get(proxied.port, "/px/good/")[0] == 200
    settled = proxied.settled_requests("px", since=mark, seconds=5.0)
    assert counting.waits == 0, "the wait waited although nothing was in flight"
    assert [(r.project, r.status) for r in settled] == [("good", 200)]


#: The one deadline of the held-handler control, from the first request to the last assertion.
HOLD_DEADLINE_SECONDS = 60.0


class _HeldGate(threading.Event):
    """An event for a handler that must stay held until the test releases it.

    A wait with a timeout gives up at once, as every timed wait does on a host slow enough for the
    test to outlast it, so a handler gated on it that waited with a timeout of its own would be
    released early. Only ``set`` releases an untimed wait.
    """

    def wait(self, timeout: float | None = None) -> bool:
        """Give up at once when a timeout is given; otherwise wait for ``set``."""
        if timeout is not None:
            return False
        return super().wait()


def test_a_handler_held_in_the_relay_is_waited_for_and_its_502_fails_the_relay_check(
    proxied: IndexServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request still in flight fails the wait; released, the 502 it records is in the snapshot.

    A snapshot taken while the handler is held holds no failure and passes the relay check, which
    is how a 502 that arrived after the check went unseen. The handler is held until the test
    releases it, in ``finally``, whatever the successful reads take; one outer deadline for the
    whole control releases it if the control overruns, and the control then fails.
    """
    entered = threading.Event()
    gate = _HeldGate()
    overran = threading.Event()
    real = proxied.relay

    def held(project: str, accept: str) -> installer_index.Relayed:
        if project != "held":
            return real(project, accept)
        entered.set()
        gate.wait()
        return installer_index._refused("HTTP 503")

    def expire() -> None:
        overran.set()
        gate.set()

    monkeypatch.setattr(proxied, "relay", held)
    base = f"{proxied.url}/px/"
    log = "\n".join(
        f"Getting page {base}{project}/\nFetched page {base}{project}/ as text/html"
        for project in RELAYED_PAGES
    )
    mark = proxied.mark("px")
    watchdog = threading.Timer(HOLD_DEADLINE_SECONDS, expire)
    watchdog.start()
    try:
        with socket.create_connection(("127.0.0.1", proxied.port), timeout=5) as slow:
            slow.sendall(b"GET /px/held/ HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            assert entered.wait(HOLD_DEADLINE_SECONDS), "the handler never reached the relay"
            for project in RELAYED_PAGES:
                assert raw_get(proxied.port, f"/px/{project}/")[0] == 200
            early = proxied.requests("px", since=mark)
            assert not [r for r in early if r.status == 502], "the held handler was released early"
            check_relays(early, log, base_url=base, manifest=["demo"])
            with pytest.raises(AssertionError, match=r"in flight after 0\.3 s"):
                proxied.settled_requests("px", since=mark, seconds=0.3)
            gate.set()
            settled = proxied.settled_requests("px", since=mark, seconds=READ_DEADLINE_SECONDS)
    finally:
        watchdog.cancel()
        watchdog.join()
        gate.set()
    assert not overran.is_set(), f"the control outlasted its {HOLD_DEADLINE_SECONDS} s deadline"
    assert [(r.status, r.upstream) for r in settled if r.project == "held"] == [(502, "HTTP 503")]
    with pytest.raises(AssertionError, match="relays that failed"):
        check_relays(settled, log, base_url=base, manifest=["demo"])


def test_a_send_that_fails_and_is_asked_again_leaves_a_cut_record_beside_the_complete_one(
    proxied: IndexServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write is a cut record, and the retry's complete record stands beside it.

    The first write is made to fail, so the cut record does not depend on how a client's connection
    ends. The check of a step then excuses the cut record by the complete one pip read.
    """
    real = installer_index.write_counted
    failed: list[bool] = []

    def failing_once(stream: object, body: bytes, outcome: object, chunk_size: int) -> None:
        if failed:
            real(stream, body, outcome, chunk_size)
            return
        failed.append(True)
        real(_ShortStream(limit=0), body, outcome, chunk_size)

    monkeypatch.setattr(installer_index, "write_counted", failing_once)
    assert raw_get(proxied.port, "/px/good/")[0] == 200
    assert raw_get(proxied.port, "/px/good/")[0] == 200
    cut, whole = sorted(
        (r for r in proxied.requests("px") if r.project == "good"), key=lambda r: r.began
    )
    assert (cut.complete, cut.sent, cut.status, cut.upstream) == (False, 0, 200, "200")
    assert (whole.complete, whole.status, whole.upstream) == (True, 200, "200")
    assert whole.sent > 0
