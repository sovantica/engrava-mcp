"""Run a documented command in a hermetic environment and talk MCP to the server it starts.

The documentation tests execute the commands a reader types. Each one runs with a working
directory of its own and an environment built from an allowlist: ``PATH`` is the test
environment's ``bin`` directory and the system directories, ``HOME`` is a temporary directory,
and nothing else is inherited. ``python`` and ``engrava-mcp`` therefore resolve inside the test
environment or not at all, and a variable of the developer's shell cannot change a result.

The server speaks newline-delimited JSON-RPC on stdio. :class:`McpProcess` is a small client
for it: it answers ``initialize``, lists and calls tools, and ends the server through stdin EOF
or a signal, with a bounded wait.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

#: Directories a system tool (``git``, ``node``) is resolved from.
SYSTEM_DIRS = ("/usr/local/bin", "/usr/bin", "/bin")

#: The protocol version a documentation test announces; the server answers with its own.
CLIENT_PROTOCOL_VERSION = "2025-06-18"

#: How long a launched server may take to answer, and to end after stdin is closed.
ANSWER_TIMEOUT_SECONDS = 60.0
EXIT_TIMEOUT_SECONDS = 30.0

#: How long the reader of a server's stdout may take to stop once the server has ended. It stops
#: at end of file, which a descendant that kept the pipe's write end postpones.
PUMP_STOP_SECONDS = 30.0


@contextlib.contextmanager
def temporary_tree(prefix: str = "docs-case-") -> Iterator[Path]:
    """Yield a directory of the case's own and remove it afterwards, whatever the case did.

    A case that builds a clone, a virtual environment, ``node_modules`` or a package cache does it
    in such a directory. Pytest's own temporary directories are kept after a run (the last three
    runs, and every one of them when the run names its base directory), which would keep that
    tree too.
    """
    root = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield root
    finally:
        remove_tree(root)


def _make_removable(root: Path) -> None:
    """Give the owner full access to every directory of a tree, so that its entries can be removed.

    On POSIX, removing an entry needs write and execute permission on the directory that holds it
    and says nothing of the entry's own mode, so only directories are changed, and a file keeps
    its mode. That matters for a clone made with ``git clone``: its object files can be hard links
    to the checkout it was made from, so changing the mode of one of them would change it for the
    checkout too. A symbolic link is never followed, so nothing outside the tree is changed.
    """
    pending = [root]
    while pending:
        directory = pending.pop()
        if directory.is_symlink():
            continue
        directory.chmod(stat.S_IRWXU)
        with os.scandir(directory) as entries:
            pending.extend(Path(e.path) for e in entries if e.is_dir(follow_symlinks=False))


def remove_tree(root: Path) -> None:
    """Remove a tree, repairing the permissions that stop it, and raise if it still stays.

    A read-only directory (a clone's object directories, a package cache) makes the first removal
    fail; the directories are made accessible and the removal is tried once more. No file's own
    mode is changed (see :func:`_make_removable`). A failure of that second removal is not
    swallowed: a tree left behind is an error of the case that built it.

    Raises:
        OSError: When the tree cannot be removed after its directories were repaired.

    """
    try:
        shutil.rmtree(root)
    except OSError:
        _make_removable(root)
        shutil.rmtree(root)


#: Names of the trees that are heavy enough to need a case-owned directory, not ``tmp_path``: the
#: installed or cached ones, and a ``.git`` directory (a repository that pytest would keep).
HEAVY_TREE_NAMES = frozenset(
    {"node_modules", "npm-cache", ".venv", "venv", "site-packages", "uv-cache", "pythons", ".git"}
)


def leftover_trees(root: Path) -> list[str]:
    """List the heavy trees found under a directory, as paths relative to it.

    A symlink to one is not a tree of its own and is not listed.
    """
    return [
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*"))
        if path.name in HEAVY_TREE_NAMES and path.is_dir() and not path.is_symlink()
    ]


def environment_bin() -> Path:
    """The ``bin`` directory of the environment the tests run in (not symlink-resolved)."""
    return Path(sys.executable).parent


def hermetic_env(home: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build an environment from the allowlist.

    Args:
        home: A temporary directory that becomes ``HOME``.
        extra: The case's own variables; they win over the allowlist.

    Returns:
        The environment: ``PATH`` (the test environment's ``bin`` and the system directories),
        ``HOME``, ``LANG`` and ``LC_ALL``, then ``extra``.

    """
    home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.pathsep.join([str(environment_bin()), *SYSTEM_DIRS]),
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    env.update(extra or {})
    return env


def resolve_in_environment(name: str, env: Mapping[str, str]) -> str:
    """Resolve a command on the case's ``PATH`` and require it to lie in the test environment.

    Args:
        name: The command word as documented (``engrava-mcp``, ``python``).
        env: The case's environment.

    Returns:
        The absolute path of the command.

    Raises:
        AssertionError: When the command is missing or resolves outside the test environment.

    """
    found = shutil.which(name, path=env["PATH"])
    assert found is not None, f"{name!r} is not on the case PATH {env['PATH']!r}"
    assert Path(found).parent == environment_bin(), (
        f"{name!r} resolves to {found}, outside the test environment {environment_bin()}"
    )
    return found


#: The variable that names the directory holding the job's Node tools (``node``, ``npm``, ``npx``).
NODE_DIR_VARIABLE = "ENGRAVA_DOCS_NODE_DIR"


def resolve_node_tool(name: str) -> str:
    """Resolve one of the job's Node tools from an approved directory, not the ambient ``PATH``.

    The approved directories are the one ``ENGRAVA_DOCS_NODE_DIR`` names (the job names where its
    Node is installed) and the system directories. A relative directory is made absolute here, once,
    against the working directory of the lookup (without following symlinks), so the tool that is
    found is the tool that runs, from whatever working directory a case gives its child.
    """
    named = os.environ.get(NODE_DIR_VARIABLE)
    directories = [
        *([os.path.abspath(named)] if named else []),  # noqa: PTH100 - normalised, no symlinks
        *SYSTEM_DIRS,
    ]
    found = shutil.which(name, path=os.pathsep.join(directories))
    assert found is not None, (
        f"{name!r} is not in {directories}: name the job's Node in {NODE_DIR_VARIABLE}"
    )
    return found


def node_environment(home: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The hermetic environment for a Node tool, with a package cache that belongs to the case.

    ``PATH`` is the directory of the approved ``node`` first and then the system directories, so a
    child that runs a bare ``node`` (the release generator, an npm script) runs the provisioned
    one, whatever else the test interpreter's own ``bin`` directory holds. Python is not found
    through ``PATH`` at all: a case runs it by absolute path (see :func:`with_test_python`). npm's
    cache is a directory under ``home``, so nothing of the developer's machine is read or written.
    """
    env = hermetic_env(
        home,
        {
            "NPM_CONFIG_UPDATE_NOTIFIER": "false",
            "NPM_CONFIG_CACHE": str(home / "npm-cache"),
            **(extra or {}),
        },
    )
    node_directory = str(Path(resolve_node_tool("node")).parent)
    env["PATH"] = os.pathsep.join([node_directory, *SYSTEM_DIRS])
    return env


def with_test_python(argv: Sequence[str]) -> list[str]:
    """Return a documented command with its ``python`` replaced by the test interpreter.

    The interpreter is named by the absolute path the tests run in, so which Python a child runs
    never depends on ``PATH``.

    Raises:
        AssertionError: When the command does not start with ``python``.

    """
    assert argv, "an empty command does not start with python"
    assert argv[0] == "python", f"{list(argv)} does not start with python"
    return [sys.executable, *argv[1:]]


def resolve_system_tool(name: str) -> str:
    """Resolve a system tool (``git``, ``node``, ``npm``, ``npx``) from the system directories."""
    found = shutil.which(name, path=os.pathsep.join(SYSTEM_DIRS))
    assert found is not None, f"{name!r} is not in {SYSTEM_DIRS}"
    return found


@dataclass
class McpProcess:
    """A launched MCP server and a client for its stdio.

    Attributes:
        argv: The command to run, already resolved.
        env: The exact environment of the process.
        cwd: Its working directory.

    """

    argv: Sequence[str]
    env: Mapping[str, str]
    cwd: Path
    stderr_path: Path | None = None
    _process: subprocess.Popen[bytes] | None = field(default=None, init=False, repr=False)
    _lines: queue.Queue[bytes | None] = field(default_factory=queue.Queue, init=False, repr=False)
    _next_id: int = field(default=1, init=False, repr=False)
    _stderr: IO[bytes] | None = field(default=None, init=False, repr=False)
    _pump_thread: threading.Thread | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> Self:
        """Start the process."""
        self.cwd.mkdir(parents=True, exist_ok=True)
        stderr_path = self.stderr_path or self.cwd / "server-stderr.txt"
        self.stderr_path = stderr_path
        self._stderr = stderr_path.open("wb")
        self._process = subprocess.Popen(  # noqa: S603
            list(self.argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env=dict(self.env),
            cwd=self.cwd,
        )
        self._pump_thread = threading.Thread(target=self._pump, daemon=True)
        self._pump_thread.start()
        return self

    def __exit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        """End the process (stdin EOF, then kill after a bounded wait).

        A failure to end it is not hidden: it is raised, and chained to the error that was
        already in flight, if one was.
        """
        try:
            self.close()
        except Exception as error:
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
        try:
            for line in process.stdout:
                self._lines.put(line)
            self._lines.put(None)
        finally:
            process.stdout.close()

    @property
    def stderr_text(self) -> str:
        """What the server wrote to stderr so far."""
        assert self.stderr_path is not None
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")

    def send(self, message: Mapping[str, Any]) -> None:
        """Write one JSON-RPC message."""
        assert self._process is not None
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
        self._process.stdin.flush()

    def request(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Send a request and wait for its response.

        Args:
            method: The JSON-RPC method.
            params: Its parameters.

        Returns:
            The response message.

        Raises:
            AssertionError: When the server ends or does not answer in time.

        """
        request_id = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        while True:
            try:
                line = self._lines.get(timeout=ANSWER_TIMEOUT_SECONDS)
            except queue.Empty:
                seconds = ANSWER_TIMEOUT_SECONDS
                message = f"no answer to {method!r} in {seconds} s; stderr: {self.stderr_text}"
                raise AssertionError(message) from None
            if line is None:
                message = (
                    f"the server ended before answering {method!r}; stderr: {self.stderr_text}"
                )
                raise AssertionError(message)
            parsed = json.loads(line)
            if parsed.get("id") == request_id:
                assert isinstance(parsed, dict)
                return parsed

    def initialize(self) -> dict[str, Any]:
        """Run the handshake and return the ``initialize`` result."""
        response = self.request(
            "initialize",
            {
                "protocolVersion": CLIENT_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "documentation-test", "version": "0"},
            },
        )
        assert "result" in response, f"initialize failed: {response}"
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        result = response["result"]
        assert isinstance(result, dict)
        return result

    def list_tool_names(self) -> list[str]:
        """List the tools the server advertises, by name."""
        response = self.request("tools/list")
        return [tool["name"] for tool in response["result"]["tools"]]

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Call a tool and return its result (the ``result`` member of the response)."""
        response = self.request("tools/call", {"name": name, "arguments": dict(arguments)})
        assert "result" in response, f"{name} failed: {response}"
        result = response["result"]
        assert isinstance(result, dict)
        return result

    def end_by_signal(self, signum: int) -> int:
        """Send the server one signal, with its stdin still open, and wait for it to end.

        Args:
            signum: The signal to send.

        Returns:
            The exit status.

        Raises:
            subprocess.TimeoutExpired: When the server is still running after
                :data:`EXIT_TIMEOUT_SECONDS`; leaving the context then kills it.

        """
        assert self._process is not None
        self._process.send_signal(signum)
        return self._process.wait(timeout=EXIT_TIMEOUT_SECONDS)

    def close(self) -> int | None:
        """Close stdin and wait a bounded time for the server to exit; kill it otherwise.

        The reader of the server's stdout closes the pipe itself when it stops, so a reader
        that has not stopped within :data:`PUMP_STOP_SECONDS` of the exit, because a
        descendant of the server still holds the pipe's write end, is a failure of the
        teardown and is raised.

        Returns:
            The exit status, or ``None`` when the process had to be killed.

        Raises:
            RuntimeError: When the reader of the server's stdout is still running.

        """
        process = self._process
        if process is None:
            return None
        if process.stdin is not None and not process.stdin.closed:
            with contextlib.suppress(OSError):
                process.stdin.close()
        try:
            status = process.wait(timeout=EXIT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            status = None
        pump = self._pump_thread
        if pump is not None:
            pump.join(PUMP_STOP_SECONDS)
            if pump.is_alive():
                message = f"{list(self.argv)}: the reader of its stdout did not stop"
                raise RuntimeError(message)
        return status


def run_to_exit(
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    *,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    """Run a command to completion with empty stdin and capture its output as text."""
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.run(  # noqa: S603
        list(argv),
        env=dict(env),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
