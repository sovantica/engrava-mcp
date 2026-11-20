"""A deadline for a test that neither the test nor the test runner can stall or cancel.

A test that waits on a worker thread, a subprocess or a lock can wait for ever, and a run
that never ends tells nobody what it was waiting for.  :func:`bounded_by` arms a deadline
that is kept by a process of its own, so nothing that happens in the test process, a
thread that never returns, a lock, a full pipe or the interpreter's own lock, stands
between the deadline and its enforcement.

When the deadline is armed, a small watchdog process is started.  It counts from its own
start and does three things:

1. at the deadline it sends ``SIGUSR1`` to the test process, where
   :func:`faulthandler.register` has the tracebacks of all threads written to the real
   standard error, by the C code of the interpreter, without the interpreter's lock;
2. it waits for a grace interval, which is how long that report may take;
3. it sends ``SIGKILL``.

The test process kills and reaps the watchdog when the block ends, so a test that finishes
before the deadline is never signalled.  A deadline that cannot be armed, because the
watchdog cannot be started, is an error: the test does not run unbounded.

It does not use ``faulthandler.dump_traceback_later``, which is one timer for the whole
process: the test runner keeps it for its own ``faulthandler_timeout``, and would cancel it
as soon as a test fails.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest

#: How long, in seconds, the report may take to write once the deadline has passed.  After
#: that the watchdog kills the process without it.
GRACE_SECONDS = 5.0

#: The watchdog's source, run as ``python -c`` with the process id of the test process, the
#: deadline and the grace, in seconds.  One clock decides: both signals are timed from the
#: watchdog's own start.  A watchdog whose test process has already ended (it is no longer
#: its parent) signals nobody, since the process id may belong to another process by then.
WATCHDOG = """
import os
import signal
import sys
import time

pid, deadline, grace = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
start = time.monotonic()

time.sleep(max(0.0, start + deadline - time.monotonic()))
if os.getppid() == pid:
    os.kill(pid, signal.SIGUSR1)
    time.sleep(max(0.0, start + deadline + grace - time.monotonic()))
    if os.getppid() == pid:
        os.kill(pid, signal.SIGKILL)
"""


@contextmanager
def watchdog(
    seconds: float, *, report_fd: int, grace: float = GRACE_SECONDS
) -> Iterator[subprocess.Popen[bytes]]:
    """Kill the process if the block does not finish within ``seconds``.

    Args:
        seconds: How long the block may take.
        report_fd: A file descriptor of the real standard error, which the tracebacks of all
            threads are written to when the deadline passes.
        grace: How long after the deadline the process is killed, whether or not the
            tracebacks have been written.

    Yields:
        The watchdog process, which is running for as long as the block does; it is killed
        and reaped when the block ends, however it ends.

    Raises:
        OSError: When the watchdog cannot be started.  Nothing is armed then.

    """
    faulthandler.register(signal.SIGUSR1, file=report_fd, all_threads=True)
    try:
        process = subprocess.Popen(  # noqa: S603 - runs this interpreter on a fixed script
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                WATCHDOG,
                str(os.getpid()),
                str(seconds),
                str(grace),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )
    except BaseException:
        faulthandler.unregister(signal.SIGUSR1)
        raise
    try:
        yield process
    finally:
        # Killed before the handler is removed, so no signal can arrive at a process that
        # no longer handles it.
        process.kill()
        process.wait()
        faulthandler.unregister(signal.SIGUSR1)


@contextmanager
def bounded_by(
    seconds: float, capfd: pytest.CaptureFixture[str], *, grace: float = GRACE_SECONDS
) -> Iterator[subprocess.Popen[bytes]]:
    """Bound a test, with its fixtures and their cleanup, by a :func:`watchdog`.

    Used from an autouse fixture that requests ``capfd``, which is where the real standard
    error is taken from: while a test runs, descriptor 2 is the capture file.

    Args:
        seconds: How long the test may take.
        capfd: Fixture that captures the descriptors; its pause is how the real standard
            error is duplicated.
        grace: How long after the deadline the process is killed whether or not the report
            has been written.

    Yields:
        The watchdog process.

    """
    with capfd.disabled():
        report_fd = os.dup(2)
    try:
        with watchdog(seconds, report_fd=report_fd, grace=grace) as process:
            yield process
    finally:
        os.close(report_fd)
