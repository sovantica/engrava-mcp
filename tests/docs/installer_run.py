"""Processes of the installer layer: bounded commands, a launched server, the answering process.

Every process the layer starts begins in a session of its own. When it ends, by success, failure or
timeout, the harness kills that session's process group and waits for it, so an installer that
leaves a helper behind cannot outlive its case. Every launch and every request has one monotonic
deadline for the whole operation: a message that is not the answer does not restart the wait.

For a ``uvx`` route the claim to check is which environment runs the server, so the layer finds
the answering process (``/proc``, Linux only) and asks its interpreter what it is.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import select
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Self

from packaging.utils import canonicalize_name

from tests.docs.harness import CLIENT_PROTOCOL_VERSION, remove_tree

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: How long an installer command may take, and how long a server may take to answer ``initialize``
#: (the first answer of a ``uvx`` route includes creating its environment).
COMMAND_TIMEOUT_SECONDS = 900.0
ANSWER_TIMEOUT_SECONDS = 300.0
EXIT_TIMEOUT_SECONDS = 30.0
PROBE_TIMEOUT_SECONDS = 120.0
REAP_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class Completed:
    """What a bounded command did."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    seconds: float

    @property
    def output(self) -> str:
        """Standard output and error together, as a person reads them."""
        return f"{self.stdout}{self.stderr}"


def remove_existing(path: Path) -> None:
    """Remove a tree if there is one, with a checked removal: a tree that stays is an error.

    Nothing is ignored: an absent tree is nothing to remove, and a present one that cannot be
    removed (after its directories were repaired, see
    :func:`tests.docs.harness.remove_tree`) raises.
    """
    if path.exists():
        remove_tree(path)


def kill_group(process: subprocess.Popen[Any]) -> None:
    """Kill the process group of a process that was started in a session of its own."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


def run_command(
    argv: Sequence[str | Path],
    env: Mapping[str, str],
    cwd: Path,
    *,
    timeout: float = COMMAND_TIMEOUT_SECONDS,
    stdin_text: str | None = None,
    check: bool = True,
) -> Completed:
    """Run a command in a session of its own, within one deadline, and reap its process group.

    Args:
        argv: The command, run exactly as given.
        env: The exact environment of the process.
        cwd: Its working directory, created if missing.
        timeout: The deadline for the whole command, in seconds.
        stdin_text: Text for the command's standard input; none by default (it reads end of file).
        check: Whether a non-zero exit fails the call with the command's output.

    Returns:
        The exit status and output.

    Raises:
        AssertionError: When the command times out, or exits non-zero while ``check`` is true.

    """
    words = tuple(str(word) for word in argv)
    cwd.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    process = subprocess.Popen(  # noqa: S603
        words,
        env=dict(env),
        cwd=cwd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        try:
            stdout, stderr = process.communicate(input=stdin_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(process)
            try:
                stdout, stderr = process.communicate(timeout=REAP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", "(the output could not be collected after the kill)"
    finally:
        kill_group(process)
        try:
            process.wait(timeout=REAP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            message = f"{list(words)} could not be reaped within {REAP_TIMEOUT_SECONDS} s"
            raise AssertionError(message) from None
    result = Completed(
        words, process.returncode, stdout or "", stderr or "", time.monotonic() - started
    )
    if timed_out:
        message = f"{list(words)} did not finish in {timeout} s:\n{result.output}"
        raise AssertionError(message)
    if check:
        assert result.returncode == 0, f"{list(words)} exited {result.returncode}:\n{result.output}"
    return result


# ----- a launched MCP server ---------------------------------------------------------------------


class ServerProcess:
    """A launched MCP server: its pipes are the test's own, so its descriptors can be recognised.

    The server speaks newline-delimited JSON-RPC on stdio. Every request waits against one
    monotonic deadline for the whole operation, and the process starts in a session of its own so
    that closing it reaps whatever it started (``uvx`` starts the environment's server as a child).
    """

    def __init__(self, argv: Sequence[str | Path], env: Mapping[str, str], cwd: Path) -> None:
        self.argv = tuple(str(word) for word in argv)
        self.env = dict(env)
        self.cwd = cwd
        self.stderr_path = cwd / "server-stderr.txt"
        self._process: subprocess.Popen[bytes] | None = None
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._next_id = 1
        self._stderr: IO[bytes] | None = None
        self._pump_thread: threading.Thread | None = None
        self._closed = False
        self._status: int | None = None

    def __enter__(self) -> Self:
        """Start the process, and kill and reap it again if anything after the start fails."""
        self.cwd.mkdir(parents=True, exist_ok=True)
        self._stderr = self.stderr_path.open("wb")
        try:
            self._process = subprocess.Popen(  # noqa: S603
                list(self.argv),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                env=self.env,
                cwd=self.cwd,
                start_new_session=True,
            )
        except BaseException:
            self._stderr.close()
            raise
        try:
            self._start_pump()
        except BaseException as error:
            try:
                self.close()
            finally:
                self._stderr.close()
            del error
            raise
        return self

    def _start_pump(self) -> None:
        """Start the thread that reads the server's standard output into the queue."""
        self._pump_thread = threading.Thread(target=self._pump, daemon=True)
        self._pump_thread.start()

    def __exit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        """End the process and everything it started; a failure to do so is raised.

        A failure while closing is not hidden: it is raised, and chained to the error that was
        already in flight, if one was.
        """
        try:
            self.close()
        except BaseException as error:
            if exc is not None:
                raise error from exc
            raise
        finally:
            if self._stderr is not None:
                self._stderr.close()

    def _pump(self) -> None:
        process = self._process
        assert process is not None
        assert process.stdout is not None
        for line in process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    @property
    def pid(self) -> int:
        """The process id of the launched command."""
        assert self._process is not None
        return self._process.pid

    @property
    def pipe_inodes(self) -> tuple[int, int]:
        """The inodes of the two pipes the test created, standard input and standard output."""
        process = self._process
        assert process is not None
        assert process.stdin is not None
        assert process.stdout is not None
        return os.fstat(process.stdin.fileno()).st_ino, os.fstat(process.stdout.fileno()).st_ino

    @property
    def stderr_text(self) -> str:
        """What the server wrote to standard error so far."""
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")

    def _write(self, payload: bytes, deadline: float) -> None:
        """Write to standard input, waiting for room no longer than the deadline allows."""
        process = self._process
        assert process is not None
        assert process.stdin is not None
        descriptor = process.stdin.fileno()
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                message = "the server did not read its standard input before the deadline"
                raise AssertionError(message)
            _readable, writable, _error = select.select([], [descriptor], [], remaining)
            if writable:
                view = view[os.write(descriptor, view[:4096]) :]

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = ANSWER_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Send a request and wait for its response within one deadline.

        The deadline starts before the request is written, the write waits no longer than it
        allows, and the wait fails as soon as the time is up, without reading further messages.

        Raises:
            AssertionError: When the server ends or does not answer within ``timeout`` seconds in
                all, however many other messages arrive meanwhile.

        """
        deadline = time.monotonic() + timeout
        request_id = self._next_id
        self._next_id += 1
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        self._write(json.dumps(message).encode("utf-8") + b"\n", deadline)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                text = f"no answer to {method!r} in {timeout} s; stderr: {self.stderr_text}"
                raise AssertionError(text)
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                text = f"no answer to {method!r} in {timeout} s; stderr: {self.stderr_text}"
                raise AssertionError(text) from None
            if line is None:
                text = f"the server ended before answering {method!r}; stderr: {self.stderr_text}"
                raise AssertionError(text)
            parsed = json.loads(line)
            assert isinstance(parsed, dict), f"the server sent {parsed!r}, not a JSON object"
            if parsed.get("id") == request_id:
                return parsed

    def initialize(self, *, timeout: float = ANSWER_TIMEOUT_SECONDS) -> dict[str, Any]:
        """Run the handshake and return the ``initialize`` result."""
        response = self.request(
            "initialize",
            {
                "protocolVersion": CLIENT_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "documentation-test", "version": "0"},
            },
            timeout=timeout,
        )
        assert "result" in response, f"initialize failed: {response}"
        notice = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._write(notice.encode() + b"\n", time.monotonic() + EXIT_TIMEOUT_SECONDS)
        result = response["result"]
        assert isinstance(result, dict)
        return result

    def close(self) -> int | None:
        """Close standard input, wait for the exit, then kill the whole group and collect it.

        Every step draws on one teardown deadline, and the call is idempotent: a second call
        returns the first one's status.

        Returns:
            The exit status, or ``None`` when the process had to be killed.

        Raises:
            RuntimeError: When the process is still not collected, or the pump thread still runs,
                at the end of the deadline.

        """
        process = self._process
        if process is None or self._closed:
            return self._status
        self._closed = True
        deadline = time.monotonic() + EXIT_TIMEOUT_SECONDS + REAP_TIMEOUT_SECONDS
        problems: list[str] = []
        status: int | None = None
        try:
            if process.stdin is not None and not process.stdin.closed:
                with contextlib.suppress(OSError):
                    process.stdin.close()
            try:
                status = process.wait(timeout=EXIT_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                status = None
        finally:
            kill_group(process)
            try:
                process.wait(timeout=max(deadline - time.monotonic(), 0.1))
            except subprocess.TimeoutExpired:
                problems.append("the process was not collected after the kill")
        pump = self._pump_thread
        if pump is not None:
            pump.join(max(deadline - time.monotonic(), 0.1))
            if pump.is_alive():
                problems.append("the pump thread did not stop")
        if process.stdout is not None and (pump is None or not pump.is_alive()):
            process.stdout.close()
        self._status = status
        if problems:
            message = f"{list(self.argv)}: {'; '.join(problems)}"
            raise RuntimeError(message)
        return status


# ----- which process answered --------------------------------------------------------------------


def _stat_fields(pid: int) -> tuple[int, str] | None:
    """The parent pid and state of a process from ``/proc/<pid>/stat``, or ``None`` if it ended."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    after_name = raw.rpartition(")")[2].split()
    return int(after_name[1]), after_name[0]


def process_tree(root: int) -> list[int]:
    """The process ``root`` and every descendant of it, found through ``/proc/<pid>/stat``."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        fields = _stat_fields(int(entry.name))
        if fields is not None:
            children.setdefault(fields[0], []).append(int(entry.name))
    found = [root]
    for pid in found:
        found.extend(child for child in children.get(pid, []) if child not in found)
    return found


@dataclass(frozen=True)
class Candidate:
    """What ``/proc`` says about one process of the launched tree."""

    pid: int
    exe: str
    argv: tuple[str, ...]
    pipes: frozenset[int]

    def describe(self) -> str:
        """A line for a failure message."""
        return f"pid {self.pid} exe={self.exe} argv={list(self.argv)} pipes={sorted(self.pipes)}"


def describe_process(pid: int) -> Candidate | None:
    """Read a process's executable, command line and pipe inodes, or ``None`` if it ended."""
    try:
        exe = str(Path(f"/proc/{pid}/exe").readlink())
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        descriptors = list(Path(f"/proc/{pid}/fd").iterdir())
    except OSError:
        return None
    pipes = set()
    for descriptor in descriptors:
        try:
            target = str(descriptor.readlink())
        except OSError:
            continue  # the descriptor was closed while the directory was read
        found = re.fullmatch(r"pipe:\[(\d+)\]", target)
        if found:
            pipes.add(int(found[1]))
    argv = tuple(part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part)
    return Candidate(pid, exe, argv, frozenset(pipes))


@dataclass(frozen=True)
class Answering:
    """The process that answered ``initialize`` and the interpreter it runs."""

    pid: int
    python: Path
    argv: tuple[str, ...]


def find_answering_process(
    server: ServerProcess, base_interpreter: Path, script: str, root: Path
) -> Answering:
    """Identify the one process of the launched tree that is the server, and where it runs from.

    The answering process is the unique one that meets all three conditions: its executable is
    the same file as the job's base interpreter; its command line runs the console script
    ``script``; and it holds descriptors on both pipes the test created, with inodes compared
    across all its descriptors (the MCP SDK points descriptor 0 at ``/dev/null`` while serving, and
    the ``uv`` launcher holds the pipes too but is not an interpreter). Zero matches, or more than
    one, fails. The interpreter path is ``argv[0]`` as the kernel gave it, not resolved through
    symlinks; it must be absolute and lie under ``root``.

    Args:
        server: The launched server, after ``initialize`` succeeded.
        base_interpreter: The job's base interpreter.
        script: The console script's name (``engrava-mcp``).
        root: The directory the interpreter must lie under: ``UV_TOOL_DIR/engrava-mcp`` for an
            installed tool, the case's ``UV_CACHE_DIR`` for a plain ``uvx``.

    Raises:
        AssertionError: When no process or several meet the conditions, or the interpreter is not
            an absolute path under ``root``.

    """
    wanted = set(server.pipe_inodes)
    candidates = [
        found for pid in process_tree(server.pid) if (found := describe_process(pid)) is not None
    ]
    matches = []
    for candidate in candidates:
        try:
            same = Path(candidate.exe).samefile(base_interpreter)
        except OSError:
            same = False
        runs_script = len(candidate.argv) > 1 and Path(candidate.argv[1]).name == script
        if same and runs_script and wanted <= candidate.pipes:
            matches.append(candidate)
    tree = "\n".join(candidate.describe() for candidate in candidates)
    assert len(matches) == 1, (
        f"expected one process running {script} from {base_interpreter} that holds the pipes "
        f"{sorted(wanted)}, found {len(matches)}; the launched tree is:\n{tree}"
    )
    argv0 = matches[0].argv[0]
    assert os.path.isabs(argv0), f"argv[0] {argv0!r} is not an absolute path"  # noqa: PTH117
    assert os.path.normpath(argv0) == argv0, f"argv[0] {argv0!r} is not a normalised path"
    assert argv0.startswith(f"{root}{os.sep}"), (
        f"the answering interpreter {argv0} is not under {root}"
    )
    return Answering(matches[0].pid, Path(argv0), matches[0].argv)


# ----- asking an environment what it is -----------------------------------------------------------

_REPORT = """
import importlib.metadata as md, json, sys, sysconfig
paths = sysconfig.get_paths()
versions, locations = {}, {}
for name in sys.argv[1:]:
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        versions[name] = locations[name] = None
        continue
    versions[name] = dist.version
    locations[name] = str(dist.locate_file(""))
everything = {}
for dist in md.distributions():
    everything[dist.metadata["Name"]] = dist.version
print(json.dumps({"prefix": sys.prefix, "purelib": paths["purelib"], "scripts": paths["scripts"],
                  "versions": versions, "locations": locations, "distributions": everything}))
"""


@dataclass(frozen=True)
class EnvReport:
    """What an environment's interpreter reports about itself and some distributions."""

    prefix: str
    purelib: Path
    scripts: Path
    versions: dict[str, str | None]
    locations: dict[str, str | None]
    distributions: dict[str, str]

    def pairs(self) -> set[tuple[str, str]]:
        """Every installed distribution as a normalised ``(name, version)`` pair."""
        return {
            (str(canonicalize_name(name)), version) for name, version in self.distributions.items()
        }


def report_environment(
    python: Path, names: Sequence[str], env: Mapping[str, str], cwd: Path
) -> EnvReport:
    """Run an environment's interpreter, by its path, and read what it reports.

    The interpreter runs isolated and writes no bytecode (``-I -B``), in a directory of the case's.
    """
    result = run_command(
        [python, "-I", "-B", "-c", _REPORT, *names], env, cwd, timeout=PROBE_TIMEOUT_SECONDS
    )
    data = json.loads(result.stdout)
    return EnvReport(
        prefix=data["prefix"],
        purelib=Path(data["purelib"]),
        scripts=Path(data["scripts"]),
        versions=data["versions"],
        locations=data["locations"],
        distributions=data["distributions"],
    )


def run_code(python: Path, code: str, env: Mapping[str, str], cwd: Path) -> Completed:
    """Run a snippet with an environment's interpreter, isolated and without bytecode."""
    return run_command([python, "-I", "-B", "-c", code], env, cwd, timeout=PROBE_TIMEOUT_SECONDS)
