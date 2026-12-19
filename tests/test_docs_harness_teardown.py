"""The launched-server helper of the documentation tests reports a pipe it could not release.

``McpProcess`` reads the server's standard output on a thread that closes the pipe's read end
when it stops.  Another holder of the pipe's write end keeps that thread reading, so the helper
must say so when it ends the server instead of reporting a clean teardown while the pipe is
still open.  The other holder here is a descriptor the test owns, so no process exists that
could outlive the case.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.docs import harness
from tests.docs.harness import McpProcess

if TYPE_CHECKING:
    from pathlib import Path

#: How long the helper waits for its reader in these cases, in place of the real bound.
SHORT_STOP_SECONDS = 0.5

#: Waiting for the reader once the test has released its write end.
RELEASED_STOP_SECONDS = 30


@pytest.fixture
def retained_writers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Start every launched server on a pipe whose write end the test keeps as well.

    The helper's own ``Popen`` is replaced for the case: the server gets the write end of a
    pipe the test made, and the test holds the same end until it closes it.

    Args:
        monkeypatch: Replaces ``Popen`` for the case.

    Returns:
        The write ends the test holds.

    """
    writers: list[int] = []
    real = subprocess.Popen

    def popen_with_a_retained_writer(argv: list[str], **options: object) -> subprocess.Popen[bytes]:
        read_end, write_end = os.pipe()
        writers.append(write_end)
        process = real(argv, **{**options, "stdout": write_end})  # type: ignore[call-overload]
        process.stdout = os.fdopen(read_end, "rb")
        return process

    monkeypatch.setattr(harness.subprocess, "Popen", popen_with_a_retained_writer)
    return writers


def test_a_pipe_whose_write_end_another_holder_keeps_open_is_a_teardown_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retained_writers: list[int]
) -> None:
    """The server ends, another holder keeps the pipe, and the helper raises instead of passing.

    Once the holder lets go, the reader stops and closes the pipe itself.
    """
    monkeypatch.setattr(harness, "PUMP_STOP_SECONDS", SHORT_STOP_SECONDS)
    server = McpProcess([sys.executable, "-c", "pass"], os.environ, tmp_path / "cwd")
    try:
        with pytest.raises(RuntimeError, match="the reader of its stdout did not stop"), server:
            pass
    finally:
        for writer in retained_writers:
            with contextlib.suppress(OSError):
                os.close(writer)
        pump = server._pump_thread
        if pump is not None:
            pump.join(timeout=RELEASED_STOP_SECONDS)

    assert pump is not None
    assert not pump.is_alive()
    assert server._process is not None
    assert server._process.stdout is not None
    assert server._process.stdout.closed


def test_a_server_that_ends_alone_closes_the_pipe_and_reports_nothing(tmp_path: Path) -> None:
    """The ordinary teardown raises nothing and leaves the pipe closed."""
    server = McpProcess([sys.executable, "-c", "pass"], os.environ, tmp_path / "cwd")
    with server:
        pass
    assert server._process is not None
    assert server._process.stdout is not None
    assert server._process.stdout.closed
