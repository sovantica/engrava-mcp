"""A failed open of the bare database leaves nothing behind that prints after it.

When the open of the database file fails, the process has to end with the one summary
line and nothing else.  The race this guards: the database worker thread of a
connection whose open failed can answer after the event loop has closed, and then
prints a second, misleading traceback of its own (``Event loop is closed``, from the
worker thread).  It happens in a few runs in a hundred, so one run proves nothing; the
test runs 160 fresh processes.  A loop whose selector wakes every millisecond makes the
window the race needs wide enough to hit reliably, without changing what is tested.

The processes are fresh because the race is between a thread and the end of a loop, and
a process that has run many loops cannot show it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.provider import READ_ONLY_ENV_VAR

if TYPE_CHECKING:
    from pathlib import Path

#: How many fresh processes make up one run of the test.
RUNS = 160

#: How many of them run at once.
WORKERS = 2

#: Seconds one process may take before the test gives up on it.
PROCESS_TIMEOUT_SECONDS = 60

#: What one process runs: resolve the store from ``ENGRAVA_DB_PATH``, which names a file
#: in a directory that does not exist, and let the failure end the program.
_DRIVER = """
import asyncio
import sqlite3

from engrava_mcp.config import resolve_store


def _quick_loop():
    loop = asyncio.new_event_loop()
    select = loop._selector.select
    loop._selector.select = lambda timeout=None: select(
        0.001 if timeout is None else min(timeout, 0.001)
    )
    return loop


async def main():
    try:
        await resolve_store()
    except sqlite3.OperationalError:
        pass


with asyncio.Runner(loop_factory=_quick_loop) as runner:
    runner.run(main())
"""


def _run_one(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the driver in a fresh process.

    Args:
        env: The environment the process starts with.

    Returns:
        The finished process, with its stderr captured as text.

    """
    return subprocess.run(  # noqa: S603 - the interpreter running the tests, a fixed script
        [sys.executable, "-c", _DRIVER],
        env=env,
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT_SECONDS,
        check=False,
    )


@pytest.mark.integration
@pytest.mark.slow
def test_a_failed_bare_route_open_prints_no_thread_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "no-such-directory" / "memory.db"))
    env = dict(os.environ)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        finished = list(pool.map(_run_one, [env] * RUNS))

    thread_exceptions = [run.stderr for run in finished if "Exception in thread" in run.stderr]
    failed = [run for run in finished if run.returncode != 0]
    assert thread_exceptions == [], (
        f"{len(thread_exceptions)} of {RUNS} runs: {thread_exceptions[:1]}"
    )
    assert failed == [], f"{len(failed)} of {RUNS} runs ended with an error: {failed[:1]}"
    assert [run.stderr for run in finished] == [""] * RUNS
