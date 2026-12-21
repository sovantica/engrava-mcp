"""An embedding provider's own HTTP request logging must not reach stderr.

``httpx`` logs an ``INFO`` record for every request it sends (``HTTP Request:
POST <url> ... "HTTP/1.1 200 OK"``), and the MCP SDK's own startup logging
(``mcp.server.mcpserver.utilities.logging.configure_logging``) sets the root
logger to ``INFO``. Left alone, every call this server makes to an embedding
provider -- one per stored thought with ``auto_embed`` on, one per search,
which always embeds the query text -- would write that line to stderr, and
the line names the endpoint's own URL, which can carry a credential in its
query string.

Two tests cover this at two different levels. The first is fast and
in-process: it calls the function that lowers the ``httpx`` and ``httpcore``
loggers directly and asserts the level change, resetting and restoring both
loggers' process-global state around itself so it neither depends on nor
leaks into what any other test in the suite has done to them. The second
spawns the real server as a subprocess -- exactly as ``test_stdio_smoke.py``
does -- pointed at a local fake OpenAI-compatible embeddings endpoint, and
reads the subprocess's own stderr back from a real file (the SDK's
``errlog`` parameter): the behaviour under test is the subprocess's own root
logger configuration interacting with this server's startup, which an
in-process capture cannot exercise.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest
import yaml
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from engrava_mcp import build_server
from engrava_mcp.server import _quiet_http_client_logging

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.integration

#: Length of the embedding vectors the fake endpoint below returns. Arbitrary;
#: only needs to be consistent across calls for engrava's vector backend.
_FAKE_EMBEDDING_DIMENSION = 8

#: Names of the loggers under test, mirroring :data:`engrava_mcp.server._HTTP_CLIENT_LOGGER_NAMES`.
_HTTP_CLIENT_LOGGER_NAMES = ("httpx", "httpcore")


class TestHttpClientLoggingIsQuieted:
    """``_quiet_http_client_logging`` raises ``httpx`` and ``httpcore`` to ``WARNING``.

    Both are process-global ``logging`` state, so this resets them to
    ``NOTSET`` before each case and restores whatever was there before --
    otherwise a ``build_server()`` call earlier in the suite could leave
    this test unable to observe its own effect, and this test must not
    leave either logger raised for whatever runs after it.
    """

    @pytest.fixture(autouse=True)
    def _reset_levels(self) -> Iterator[None]:
        previous = {name: logging.getLogger(name).level for name in _HTTP_CLIENT_LOGGER_NAMES}
        for name in _HTTP_CLIENT_LOGGER_NAMES:
            logging.getLogger(name).setLevel(logging.NOTSET)
        try:
            yield
        finally:
            for name, level in previous.items():
                logging.getLogger(name).setLevel(level)

    def test_raises_both_loggers_from_their_reset_state(self) -> None:
        # Pre-state, asserted explicitly: the fixture above just reset both
        # loggers, so this is not passing because some earlier test already
        # raised them.
        assert logging.getLogger("httpx").level == logging.NOTSET
        assert logging.getLogger("httpcore").level == logging.NOTSET

        _quiet_http_client_logging()

        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING

    def test_build_server_calls_it(self) -> None:
        build_server()

        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING


class _FakeEmbeddingsHandler(BaseHTTPRequestHandler):
    """Answers ``POST /embeddings`` like an OpenAI-compatible endpoint.

    Returns one fixed-length vector per input text, in the shape
    ``OpenAICompatibleProvider`` parses: ``{"data": [{"index": i,
    "embedding": [...]}, ...]}``.
    """

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw)
        texts = payload.get("input", [])
        if isinstance(texts, str):
            texts = [texts]
        body = json.dumps(
            {
                "data": [
                    {"index": index, "embedding": [0.1] * _FAKE_EMBEDDING_DIMENSION}
                    for index in range(len(texts))
                ]
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, log_format: str, *args: object) -> None:
        """Silence the handler's own per-request stderr line.

        This server runs in a background thread of the *test* process, not
        the subprocess under test, so its own access log would only clutter
        this process's output -- it has no bearing on the subprocess errlog
        the test reads.
        """


@pytest.fixture
def fake_embeddings_server() -> Iterator[int]:
    """Run a local OpenAI-compatible embeddings endpoint for the test's duration.

    Returns:
        The ephemeral port the fake server is listening on.

    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeEmbeddingsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _embeddings_config(*, db_path: Path, port: int) -> str:
    """Build an ``engrava.yaml`` pointing at the fake embeddings endpoint.

    Args:
        db_path: Path the server opens as its SQLite database.
        port: Port the fake embeddings endpoint listens on.

    Returns:
        The YAML text, with ``auto_embed`` on so ``store_thought`` also
        calls the provider, not just ``search_memory``.

    """
    return yaml.safe_dump(
        {
            "database": {"path": str(db_path)},
            "embeddings": {
                "provider": "openai-compatible",
                "model": "text-embedding-3-small",
                "api_key": "not-a-real-key",
                "base_url": f"http://127.0.0.1:{port}",
                "auto_embed": True,
            },
        }
    )


async def test_store_and_search_session_logs_no_http_request_line(
    tmp_path: Path, fake_embeddings_server: int
) -> None:
    """A store-and-search session against a fake embedding endpoint logs no request line.

    Stores a thought (embedded on write, since the config below turns
    ``auto_embed`` on) and then searches (which always embeds the query
    text), so both of this server's embedding call sites fire for real
    over a real local HTTP connection, under the same root logging
    configuration (``INFO``) the MCP SDK sets up when the subprocess
    actually runs.
    """
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        _embeddings_config(
            db_path=tmp_path / "embedding-logging.sqlite", port=fake_embeddings_server
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["ENGRAVA_MCP_CONFIG"] = str(config_path)
    env.pop("ENGRAVA_DB_PATH", None)
    env.pop("ENGRAVA_MCP_READ_ONLY", None)

    params = StdioServerParameters(command=sys.executable, args=["-m", "engrava_mcp"], env=env)
    errlog_path = tmp_path / "server-errlog.txt"

    try:
        with errlog_path.open("w", encoding="utf-8") as errlog:
            async with (
                stdio_client(params, errlog=errlog) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                stored = await session.call_tool(
                    "store_thought",
                    {"essence": "logging probe", "content": "store and search session"},
                )
                assert stored.is_error is False
                searched = await session.call_tool(
                    "search_memory", {"query_text": "store and search session"}
                )
                assert searched.is_error is False
    except (FileNotFoundError, OSError) as exc:  # pragma: no cover - sandbox guard
        pytest.skip(f"stdio subprocess could not be spawned in this environment: {exc}")

    errlog_text = errlog_path.read_text(encoding="utf-8")
    assert "HTTP Request" not in errlog_text, errlog_text
