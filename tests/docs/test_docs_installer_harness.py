"""The processes of the installer layer: deadlines, reaping, and the answering process.

The sequences run installers that start helpers and a server that an installer starts as a child.
These cases check, with small stand-ins, that the harness bounds every operation by one deadline,
kills the whole process group of whatever it started, and finds the one process that answered.
It reads ``/proc``, so the module is collected on Linux only.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from tests.docs import collection, install_support, installer_run
from tests.docs.harness import hermetic_env
from tests.docs.install_support import provisioned_uv
from tests.docs.installer_run import (
    ServerProcess,
    find_answering_process,
    process_tree,
    run_command,
)

FAKE_SERVER = """
import json, os, subprocess, sys, time
if os.environ.get("FAKE_SPAWN_COPY") and not os.environ.get("FAKE_IS_COPY"):
    subprocess.Popen([sys.executable, sys.argv[0]], env={**os.environ, "FAKE_IS_COPY": "1"})
if os.environ.get("FAKE_IS_COPY"):
    time.sleep(60)
    raise SystemExit
if os.environ.get("FAKE_CHATTER"):
    sys.stdin.readline()
    while True:
        sys.stdout.write('{"jsonrpc": "2.0", "method": "notifications/message"}\\n')
        sys.stdout.flush()
        time.sleep(0.1)
request = json.loads(sys.stdin.readline())
answer = {"jsonrpc": "2.0", "id": request["id"], "result": {"serverInfo": {"name": "fake"}}}
sys.stdout.write(json.dumps(answer) + "\\n")
sys.stdout.flush()
sys.stdin.read()
"""


def _env(tmp_path: Path) -> dict[str, str]:
    """A hermetic environment for the stand-ins: no child writes bytecode outside the case."""
    return hermetic_env(tmp_path / "home", {"PYTHONDONTWRITEBYTECODE": "1"})


def _spaced(tmp_path: Path) -> Path:
    """A directory whose name has spaces, as a temporary path can have: nothing may split it."""
    path = tmp_path / "docs cases" / "a b"
    path.mkdir(parents=True)
    return path


def _gone(pid: int) -> bool:
    """Whether a process no longer runs; a zombie waiting to be reaped is gone."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            state = (
                Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rpartition(")")[2].split()[0]
            )
        except OSError:
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def test_a_command_that_outlives_its_deadline_is_killed_with_everything_it_started(
    tmp_path: Path,
) -> None:
    """A helper the command started is killed with it; the deadline is reported, not swallowed."""
    marker = _spaced(tmp_path) / "helper.pid"
    started = time.monotonic()
    with pytest.raises(AssertionError, match=r"did not finish in 1\.0 s"):
        run_command(
            ["sh", "-c", 'sleep 300 & echo $! > "$1"; wait', "sh", str(marker)],
            _env(tmp_path),
            tmp_path,
            timeout=1.0,
        )
    assert time.monotonic() - started < 20
    assert _gone(int(marker.read_text(encoding="utf-8")))


def test_a_command_that_leaves_a_helper_behind_does_not_outlive_its_case(tmp_path: Path) -> None:
    """The helper a successful command left running is killed when the command is reaped."""
    marker = _spaced(tmp_path) / "helper.pid"
    done = run_command(
        ["sh", "-c", 'sleep 300 > /dev/null 2>&1 & echo $! > "$1"', "sh", str(marker)],
        _env(tmp_path),
        tmp_path,
    )
    assert done.returncode == 0
    assert _gone(int(marker.read_text(encoding="utf-8")))


def test_a_failing_command_reports_its_output_and_a_checked_one_may_fail(tmp_path: Path) -> None:
    """``check`` turns a non-zero exit into a failure with the output; off, it returns it."""
    argv = ["sh", "-c", "echo out; echo err >&2; exit 3"]
    with pytest.raises(AssertionError, match=r"exited 3:\nout\nerr"):
        run_command(argv, _env(tmp_path), tmp_path)
    result = run_command(argv, _env(tmp_path), tmp_path, check=False)
    assert (result.returncode, result.stdout, result.stderr) == (3, "out\n", "err\n")


def _server_at(script: Path, tmp_path: Path) -> ServerProcess:
    return ServerProcess([sys.executable, script], _env(tmp_path), tmp_path / "cwd")


def _server(tmp_path: Path, name: str = "engrava-mcp", **variables: str) -> ServerProcess:
    script = tmp_path / name
    script.write_text(FAKE_SERVER, encoding="utf-8")
    return ServerProcess(
        [sys.executable, script], {**_env(tmp_path), **variables}, tmp_path / "cwd"
    )


def test_a_request_has_one_deadline_whatever_other_messages_arrive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stream of unrelated messages does not restart the wait for the answer."""
    monkeypatch.setattr(installer_run, "EXIT_TIMEOUT_SECONDS", 1.0)
    with _server(tmp_path, FAKE_CHATTER="1") as server:
        started = time.monotonic()
        with pytest.raises(AssertionError, match=r"no answer to 'initialize' in 1\.5 s"):
            server.initialize(timeout=1.5)
        assert time.monotonic() - started < 4.0


def test_closing_a_server_kills_the_group_it_started_and_waits(tmp_path: Path) -> None:
    """A child the server started is gone after the server is closed, answered or not."""
    with _server(tmp_path, FAKE_SPAWN_COPY="1") as server:
        server.initialize(timeout=20)
        tree = process_tree(server.pid)
        assert len(tree) == 2, tree
    assert all(_gone(pid) for pid in tree)


def test_the_answering_process_is_the_one_interpreter_that_runs_the_script_and_holds_the_pipes(
    tmp_path: Path,
) -> None:
    """Behind a launcher that holds the pipes too, only the interpreter running the script does."""
    script = _spaced(tmp_path) / "engrava-mcp"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    launcher = ["sh", "-c", '"$1" "$2"; exit $?', "sh", sys.executable, str(script)]
    root = Path(sys.executable).parent.parent
    base = Path(sys._base_executable)
    with ServerProcess(launcher, _env(tmp_path), tmp_path / "cwd") as server:
        server.initialize(timeout=20)
        assert len(process_tree(server.pid)) == 2, "a launcher and the interpreter it started"
        found = find_answering_process(server, base, "engrava-mcp", root)
        assert found.pid != server.pid, "the launcher is not the answering process"
        assert found.python == Path(sys.executable)
        assert found.argv == (sys.executable, str(script))


def test_no_answering_process_or_two_of_them_or_one_outside_the_root_fails(tmp_path: Path) -> None:
    """Zero matches, two matches, and an interpreter outside the expected root each fail."""
    base = Path(sys._base_executable)
    root = Path(sys.executable).parent.parent
    with _server(tmp_path, name="another-script") as server:
        server.initialize(timeout=20)
        with pytest.raises(AssertionError, match="found 0"):
            find_answering_process(server, base, "engrava-mcp", root)
    with _server(tmp_path, FAKE_SPAWN_COPY="1") as server:
        server.initialize(timeout=20)
        with pytest.raises(AssertionError, match="found 2"):
            find_answering_process(server, base, "engrava-mcp", root)
    with _server(tmp_path) as server:
        server.initialize(timeout=20)
        with pytest.raises(AssertionError, match="is not under"):
            find_answering_process(server, base, "engrava-mcp", tmp_path / "elsewhere")
        found = find_answering_process(server, base, "engrava-mcp", root)
        assert os.path.isabs(found.python)  # noqa: PTH117


def _reaped(pid: int) -> bool:
    """Whether a process has left the process table: it ended and its parent collected it."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if not Path(f"/proc/{pid}").exists():
            return True
        time.sleep(0.05)
    return False


def test_a_request_fails_at_its_deadline_without_reading_the_messages_queued_before_it(
    tmp_path: Path,
) -> None:
    """With thousands of messages queued ahead of the answer, a tiny deadline still fails."""
    with _server(tmp_path) as server:
        for _ in range(10_000):
            server._lines.put(b'{"jsonrpc": "2.0", "method": "notifications/message"}\n')
        started = time.monotonic()
        with pytest.raises(AssertionError, match=r"no answer to 'initialize' in 0\.001 s"):
            server.initialize(timeout=0.001)
        assert time.monotonic() - started < 1.0


def test_a_message_that_is_not_an_object_is_a_failure_not_an_attribute_error(
    tmp_path: Path,
) -> None:
    """The type of a message is checked before its members are read."""
    with _server(tmp_path) as server:
        server._lines.put(b"[1, 2]\n")
        with pytest.raises(AssertionError, match="not a JSON object"):
            server.initialize(timeout=5)


def test_the_launched_process_is_reaped_when_the_pump_thread_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the child started kills its group and collects it before it propagates."""
    started: list[int] = []

    def failing(self: ServerProcess) -> None:
        started.append(self.pid)
        message = "no thread for the pump"
        raise RuntimeError(message)

    monkeypatch.setattr(installer_run.ServerProcess, "_start_pump", failing)
    with pytest.raises(RuntimeError, match="no thread for the pump"), _server(tmp_path):
        pytest.fail("the server must not be entered")
    assert started
    assert _reaped(started[0]), "the child was left in the process table"


def test_close_is_idempotent_and_every_wait_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second close returns the first status; a server that never exits is killed and reaped."""
    with _server(tmp_path) as server:
        server.initialize(timeout=20)
        pid = server.pid
        first = server.close()
        assert first == 0
        assert server.close() == first
    assert _reaped(pid)
    with _server(tmp_path, FAKE_CHATTER="1") as chatter:
        pid = chatter.pid
        monkeypatch.setattr(installer_run, "EXIT_TIMEOUT_SECONDS", 0.5)
        assert chatter.close() is None, "a server that never exits reports no status"
    assert _reaped(pid)


def _fail_inside_a_server_whose_close_raises(
    server: ServerProcess, monkeypatch: pytest.MonkeyPatch, expected: str
) -> BaseException:
    """Run a failing ``with server`` block whose ``close`` raises, and return the error raised.

    The method is restored and the real server closed whatever the expectation finds, so a case
    that fails here does not leave its child running.
    """

    def broken(self: ServerProcess) -> int | None:
        message = "the group could not be reaped"
        raise RuntimeError(message)

    def fail_inside() -> None:
        with server:
            message = "the test failed first"
            raise AssertionError(message)

    try:
        monkeypatch.setattr(installer_run.ServerProcess, "close", broken)
        with pytest.raises(RuntimeError, match=expected) as caught:
            fail_inside()
        return caught.value
    finally:
        monkeypatch.undo()
        server.close()


def test_an_error_while_closing_is_raised_and_chained_to_the_error_already_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cleanup failure is not hidden, and a test failure that was already raised is its cause."""
    raised = _fail_inside_a_server_whose_close_raises(
        _server(tmp_path), monkeypatch, "could not be reaped"
    )
    assert isinstance(raised.__cause__, AssertionError)


def test_the_real_server_of_the_close_error_case_is_closed_when_its_expectation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mismatch in the chaining case does not leave the server it started running.

    The expectation is made to fail, as it would if the error raised by ``close`` were not the
    one expected; the child must still be reaped and the patched method restored.
    """
    server = _server(tmp_path)
    original = installer_run.ServerProcess.close
    with pytest.raises(AssertionError, match="did not match"):
        _fail_inside_a_server_whose_close_raises(server, monkeypatch, "a message never raised")
    assert installer_run.ServerProcess.close is original, "the patched close was not restored"
    assert _reaped(server.pid), "the server the case started is still running"


def test_the_process_of_a_finished_command_is_reaped_and_its_helper_is_terminated(
    tmp_path: Path,
) -> None:
    """A command's own process leaves the table at once; a helper in its group is at least dead."""
    marker = _spaced(tmp_path) / "pids"
    run_command(
        ["sh", "-c", 'sleep 300 > /dev/null 2>&1 & echo "$$ $!" > "$1"', "sh", str(marker)],
        _env(tmp_path),
        tmp_path,
    )
    leader, helper = (int(word) for word in marker.read_text(encoding="utf-8").split())
    assert _reaped(leader), "the command's own process was not collected"
    assert _gone(helper)


def _fake_uv(directory: Path, script: str) -> Path:
    path = directory / "uv"
    path.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_the_uv_version_probe_runs_bounded_in_the_run_directory_with_the_builder_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe is a bounded command of its own session, in the given directory and environment."""
    fake = _fake_uv(
        tmp_path,
        'echo "uv 0.9.19 (fake)"; printf "%s %s" "$PWD" "$MARKER" > "$(dirname "$0")/seen"',
    )
    monkeypatch.setenv("ENGRAVA_DOCS_UV_FLOOR", str(fake))
    work = tmp_path / "probe-here"
    found = provisioned_uv("uv-floor", work=work, env={**_env(tmp_path), "MARKER": "builder"})
    assert found == fake
    assert (tmp_path / "seen").read_text(encoding="utf-8") == f"{work} builder"


def test_a_uv_that_never_answers_its_version_fails_at_the_deadline_and_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled provisioned executable cannot hang the run: the probe has a deadline."""
    fake = _fake_uv(tmp_path, 'sleep 300 & echo "$!" > "$(dirname "$0")/helper"; wait')
    monkeypatch.setenv("ENGRAVA_DOCS_UV_FLOOR", str(fake))
    monkeypatch.setattr(install_support, "UV_PROBE_TIMEOUT_SECONDS", 1.0)
    started = time.monotonic()
    with pytest.raises(AssertionError, match="did not finish"):
        provisioned_uv("uv-floor", work=tmp_path / "w", env=_env(tmp_path))
    assert time.monotonic() - started < 20
    assert _gone(int((tmp_path / "helper").read_text(encoding="utf-8")))


def test_a_stand_in_server_that_imports_a_module_leaves_no_bytecode_beside_it(
    tmp_path: Path,
) -> None:
    """The stand-ins run with ``PYTHONDONTWRITEBYTECODE=1``, so an import writes no ``.pyc``."""
    case = _spaced(tmp_path)
    (case / "helper_module.py").write_text("VALUE = 1\n", encoding="utf-8")
    script = case / "engrava-mcp"
    script.write_text(
        "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
        "import helper_module\n" + FAKE_SERVER,
        encoding="utf-8",
    )
    with _server_at(script, tmp_path) as server:
        server.initialize(timeout=20)
    assert not list(case.glob("__pycache__")), "the stand-in wrote bytecode beside its module"


def test_the_child_pytest_that_collects_cases_runs_without_bytecode(tmp_path: Path) -> None:
    """The collecting child is started with ``-B`` and ``PYTHONDONTWRITEBYTECODE=1``."""
    argv = collection.child_argv(["tests/docs"], "installer", everything=False)
    assert argv[:3] == [sys.executable, "-B", "-m"]
    assert argv[3] == "pytest"
    assert collection.child_env(tmp_path)["PYTHONDONTWRITEBYTECODE"] == "1"
