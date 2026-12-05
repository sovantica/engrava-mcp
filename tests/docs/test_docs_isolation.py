"""The documentation tests run their subprocesses from approved tools, caches and directories.

A tool is resolved from a directory the test names (the system directories and, for the job's
Node, the one directory its workflow names), never from whatever the ambient ``PATH`` holds; npm's
cache and every child's working directory belong to the case, not to the developer's machine or
the checkout.
"""

from __future__ import annotations

import ast
import errno
import importlib.util
import json
import os
import py_compile
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.docs import collection, conftest, harness, install_support
from tests.docs.harness import (
    NODE_DIR_VARIABLE,
    SYSTEM_DIRS,
    hermetic_env,
    leftover_trees,
    node_environment,
    remove_tree,
    resolve_node_tool,
    temporary_tree,
    with_test_python,
)
from tests.docs.install_support import (
    Case,
    Index,
    assert_in_environment,
    bytecode_modules,
    import_probe,
    path_of_file_uri,
    probe,
)
from tests.docs.registry import REPO_ROOT

if TYPE_CHECKING:
    from collections.abc import Callable


def _executable(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_a_node_tool_is_found_in_the_named_directory_whatever_the_ambient_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With ``PATH`` empty of tools, the directory the job names still resolves its Node."""
    node = _executable(tmp_path / "job-node", "node")
    monkeypatch.setenv("PATH", "/no-tools")
    monkeypatch.setenv(NODE_DIR_VARIABLE, str(node.parent))
    assert resolve_node_tool("node") == str(node)


def test_a_node_on_the_ambient_path_alone_is_not_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ``node`` that only the ambient ``PATH`` holds is neither named nor a system tool."""
    ambient = _executable(tmp_path / "ambient", "node")
    monkeypatch.setenv("PATH", str(ambient.parent))
    monkeypatch.delenv(NODE_DIR_VARIABLE, raising=False)
    try:
        found = resolve_node_tool("node")
    except AssertionError:
        found = ""
    assert found != str(ambient)
    assert found == "" or str(Path(found).parent) in SYSTEM_DIRS


def test_npm_uses_a_cache_of_the_case_and_ignores_the_ambient_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An ``NPM_CONFIG_CACHE`` in the developer's environment is not forwarded."""
    monkeypatch.setenv("NPM_CONFIG_CACHE", "/elsewhere/cache")
    node = _executable(tmp_path / "job-node", "node")
    monkeypatch.setenv(NODE_DIR_VARIABLE, str(node.parent))
    env = node_environment(tmp_path / "home")
    assert env["NPM_CONFIG_CACHE"] == str(tmp_path / "home" / "npm-cache")
    assert "/elsewhere" not in "".join(env.values())


def _node_file(directory: Path) -> Path:
    """Create the empty file that ``shutil.which("node")`` finds in a directory on this platform.

    Windows finds a command only through an extension of ``PATHEXT``, so the file is ``node.exe``
    there. It is never run: a case that needs a process runs the interpreter that runs the tests.
    """
    directory.mkdir(parents=True, exist_ok=True)
    node = directory / ("node.exe" if sys.platform == "win32" else "node")
    node.touch()
    node.chmod(0o755)
    return node


def _same_path(found: str | Path, expected: Path) -> bool:
    """Compare two paths as the platform does (Windows ignores case; ``which`` writes ``.EXE``)."""
    return os.path.normcase(found) == os.path.normcase(expected)


#: What a child needs, beside the case's own variables, to start on this platform (none on POSIX).
_STARTUP_VARIABLES = {
    name: value for name, value in os.environ.items() if name.upper() == "SYSTEMROOT"
}

#: What the child of the relative-Node case runs: it asks for a bare ``node``.
_BARE_NODE = "import shutil\nprint(shutil.which('node'))\n"


def test_a_relative_node_directory_means_the_same_directory_wherever_the_child_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The directory is made absolute at the lookup; a child in another directory finds that tool.

    The system directories are the test's own, with a ``node`` of their own, so the outcome does
    not depend on whether the host has one. The child is the interpreter that runs the tests, in
    another working directory and with the case environment, and it looks up a bare ``node``.
    """
    system = _node_file(tmp_path / "system")
    monkeypatch.setattr(harness, "SYSTEM_DIRS", (str(system.parent),))
    job = tmp_path / "job"
    node = _node_file(job / "bin")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(job)
    monkeypatch.setenv(NODE_DIR_VARIABLE, "bin")
    resolved = resolve_node_tool("node")
    assert _same_path(resolved, node)
    assert Path(resolved).is_absolute()
    env = node_environment(tmp_path / "home", _STARTUP_VARIABLES)
    assert _same_path(env["PATH"].split(os.pathsep)[0], node.parent)
    monkeypatch.chdir(elsewhere)
    child = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", _BARE_NODE],
        cwd=elsewhere,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert child.returncode == 0, child.stderr
    assert _same_path(child.stdout.strip(), node), "a bare node in another directory is this one"
    monkeypatch.setenv(NODE_DIR_VARIABLE, str(job / "bin"))
    assert _same_path(resolve_node_tool("node"), node), "an absolute directory is used as it is"
    monkeypatch.setenv(NODE_DIR_VARIABLE, "elsewhere/missing")
    assert _same_path(resolve_node_tool("node"), system), "a missing directory falls through"


def test_a_child_that_runs_a_bare_node_runs_the_provisioned_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The provisioned Node leads ``PATH`` even when the interpreter's own ``bin`` holds a Node.

    A host whose Python and Node share ``/usr/bin`` is the case: the release generator runs a bare
    ``node``, and the one that ``PATH`` finds must be the one the job named.
    """
    interpreter_bin = tmp_path / "interpreter-bin"
    _executable(interpreter_bin, "node")
    _executable(interpreter_bin, "python")
    provisioned = _executable(tmp_path / "job-node", "node")
    monkeypatch.setattr(harness, "environment_bin", lambda: interpreter_bin)
    monkeypatch.setenv(NODE_DIR_VARIABLE, str(provisioned.parent))
    env = node_environment(tmp_path / "home")
    assert shutil.which("node", path=env["PATH"]) == str(provisioned)
    assert resolve_node_tool("node") == str(provisioned)
    assert str(interpreter_bin) not in env["PATH"].split(os.pathsep)


def test_a_documented_python_is_run_by_the_absolute_path_of_the_test_interpreter() -> None:
    """The first word ``python`` becomes ``sys.executable``; nothing else is changed or accepted."""
    assert with_test_python(["python", "scripts/release_notes.py", "--changelog", "1.2.3"]) == [
        sys.executable,
        "scripts/release_notes.py",
        "--changelog",
        "1.2.3",
    ]
    assert Path(with_test_python(["python"])[0]).is_absolute()
    with pytest.raises(AssertionError, match="does not start with python"):
        with_test_python(["python3", "x"])


def _record_working_directories(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,  # noqa: ANN401 - a module
) -> list[object]:
    """Wrap ``subprocess.run`` in a module so each call's ``cwd`` is kept."""
    seen: list[object] = []
    real: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run

    def recording(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(kwargs.get("cwd"))
        return real(*args, **kwargs)

    monkeypatch.setattr(module.subprocess, "run", recording)
    return seen


def test_the_collection_child_runs_in_a_temporary_directory_not_the_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nested pytest that collects the cases is started away from the checkout."""
    seen = _record_working_directories(monkeypatch, collection)
    collection.collected.__wrapped__("external")
    assert len(seen) == 1
    cwd = Path(str(seen[0]))
    assert cwd.name.startswith("docs-census-")
    assert REPO_ROOT not in cwd.parents
    assert cwd != REPO_ROOT


def test_the_install_probe_runs_in_the_directory_it_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The interpreter probe is started in the case's directory, not the caller's."""
    seen = _record_working_directories(monkeypatch, install_support)
    python = Path(sys.executable)
    found = probe(python, ["pytest"], hermetic_env(tmp_path / "home"), tmp_path)
    assert seen == [tmp_path]
    assert found.versions["pytest"] is not None


def test_a_case_owned_directory_is_removed_after_a_pass_and_after_a_failure() -> None:
    """The directory holding a case's virtual environment is gone whichever way the case ends."""
    with temporary_tree() as passed:
        (passed / ".venv" / "Scripts").mkdir(parents=True)
        (passed / ".venv" / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    assert not passed.exists()

    kept: list[Path] = []

    def failing_case() -> None:
        with temporary_tree() as failed:
            kept.append(failed)
            (failed / ".venv").mkdir()
            message = "an assertion of the case failed"
            raise AssertionError(message)

    with pytest.raises(AssertionError, match="an assertion of the case failed"):
        failing_case()
    assert not kept[0].exists()


def _collect(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Collect cases in a child pytest started away from the checkout."""
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--rootdir={REPO_ROOT}",
            *arguments,
        ],
        cwd=tmp_path,
        env=hermetic_env(tmp_path / "home", {"PYTHONDONTWRITEBYTECODE": "1"}),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_the_windows_module_is_collected_on_windows_only_whichever_way_it_is_named(
    tmp_path: Path,
) -> None:
    """Naming the module and its marker on the command line selects its case on Windows only."""
    native_windows = sys.platform.startswith("win")
    windows = str(REPO_ROOT / "tests" / "docs" / "test_docs_windows.py")
    named = _collect(tmp_path, windows, "-m", "external")
    assert ("test_docs_windows.py::" in named.stdout) is native_windows, named.stdout
    assert named.returncode == (0 if native_windows else 5), named.stdout
    assert ("deselected" in named.stdout) is not native_windows, named.stdout
    directory = _collect(tmp_path, str(REPO_ROOT / "tests" / "docs"), "-m", "external")
    assert ("test_docs_windows.py::" in directory.stdout) is native_windows
    assert "test_docs_install.py::" in directory.stdout, "the control: another module is collected"


class _Hook:
    """A pytest hook caller that records the items it was told were deselected."""

    def __init__(self) -> None:
        self.deselected: list[object] = []

    def pytest_deselected(self, items: list[object]) -> None:
        self.deselected.extend(items)


class _Item:
    def __init__(self, path: Path) -> None:
        self.path = path


@pytest.mark.parametrize(
    ("platform", "windows_case_stays"),
    [("linux", False), ("darwin", False), ("win32", True), ("cygwin", False)],
)
def test_the_windows_filter_follows_the_platform_it_is_given(
    platform: str,
    windows_case_stays: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both hooks drop the Windows module on every platform but Windows, and only then."""
    windows = tmp_path / "test_docs_windows.py"
    other = tmp_path / "test_docs_install.py"
    assert conftest.windows_only_off_windows(windows, platform) is not windows_case_stays
    assert conftest.windows_only_off_windows(other, platform) is False
    monkeypatch.setattr(sys, "platform", platform)
    assert conftest.pytest_ignore_collect(windows, None) is (None if windows_case_stays else True)
    assert conftest.pytest_ignore_collect(other, None) is None
    hook = _Hook()
    config = types.SimpleNamespace(hook=hook)
    items = [_Item(windows), _Item(other)]
    conftest.pytest_collection_modifyitems(config, items)
    assert [item.path.name for item in items] == (
        ["test_docs_windows.py", "test_docs_install.py"]
        if windows_case_stays
        else ["test_docs_install.py"]
    )
    assert len(hook.deselected) == (0 if windows_case_stays else 1)


@pytest.mark.parametrize(
    ("platform", "linux_modules_stay"),
    [("linux", True), ("darwin", False), ("win32", False), ("cygwin", False)],
)
def test_the_linux_filter_follows_the_platform_it_is_given(
    platform: str,
    linux_modules_stay: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both hooks drop the modules that read /proc on every platform but Linux, and only then."""
    names = ["test_docs_installer.py", "test_docs_installer_harness.py"]
    paths = [tmp_path / name for name in names]
    other = tmp_path / "test_docs_install.py"
    for path in paths:
        assert conftest.linux_only_off_linux(path, platform) is not linux_modules_stay
        assert collection.collected_on(path.name, platform) is linux_modules_stay
    assert conftest.linux_only_off_linux(other, platform) is False
    assert collection.collected_on(other.name, platform) is True
    monkeypatch.setattr(sys, "platform", platform)
    for path in paths:
        assert conftest.pytest_ignore_collect(path, None) is (None if linux_modules_stay else True)
    assert conftest.pytest_ignore_collect(other, None) is None
    hook = _Hook()
    config = types.SimpleNamespace(hook=hook)
    items = [*(_Item(path) for path in paths), _Item(other)]
    conftest.pytest_collection_modifyitems(config, items)
    assert [item.path.name for item in items] == (
        [*names, "test_docs_install.py"] if linux_modules_stay else ["test_docs_install.py"]
    )
    assert len(hook.deselected) == (0 if linux_modules_stay else len(names))


def _offline_false_calls(path: Path) -> list[tuple[str, list[str]]]:
    """Each function of a module calling with ``offline=False``, with the literal refs it reads."""
    found: list[tuple[str, list[str]]] = []
    for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(function, ast.FunctionDef):
            continue
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
        if not any(
            keyword.arg == "offline"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
            for call in calls
            for keyword in call.keywords
        ):
            continue
        refs = [
            str(call.args[0].value)
            if call.args and isinstance(call.args[0], ast.Constant)
            else "<not a literal>"
            for call in calls
            if isinstance(call.func, ast.Name) and call.func.id == "example"
        ]
        found.append((function.name, refs))
    return found


def test_only_the_refresh_case_of_the_route_table_runs_without_offline_mode() -> None:
    """Uv refuses ``UV_OFFLINE`` with ``--refresh``, which only the route table's case needs."""
    found = [
        (path.name, name, refs)
        for path in sorted((REPO_ROOT / "tests" / "docs").glob("*.py"))
        for name, refs in _offline_false_calls(path)
    ]
    assert found == [
        (
            "test_docs_install.py",
            "test_uvx_refresh_runs_the_server_from_the_staged_index",
            ["I5.uvx"],
        )
    ]


def test_a_file_uri_with_escapes_names_the_directory_it_was_made_from(tmp_path: Path) -> None:
    """An installer's ``file:///a%20b`` URI compares equal to the path ``a b`` it came from."""
    directory = tmp_path / "docs examples 100%" / "engrava-mcp"
    assert "%20" in directory.as_uri()
    assert path_of_file_uri(directory.as_uri()) == directory
    with pytest.raises(AssertionError, match="not a file URI"):
        path_of_file_uri("https://example.invalid/a")


def test_a_file_uri_that_names_another_host_is_not_a_local_path() -> None:
    """The authority of a file URI is checked: only the local machine's paths are paths here."""
    assert path_of_file_uri("file:///srv/docs") == Path("/srv/docs")
    assert path_of_file_uri("file://localhost/srv/docs") == Path("/srv/docs")
    with pytest.raises(AssertionError, match="another host"):
        path_of_file_uri("file://remote.example/srv/docs")


def test_the_wheelhouse_reaches_pip_as_one_file_uri_whatever_its_path(tmp_path: Path) -> None:
    """``PIP_FIND_LINKS`` is split on white space, so a path with a space is given as a URI."""
    wheelhouse = tmp_path / "docs examples" / "wheelhouse"
    index = Index(
        tmp_path,
        wheelhouse,
        (tmp_path / "simple").as_uri(),
        wheelhouse / "a.whl",
        wheelhouse / "b.whl",
    )
    env = Case(tmp_path / "case", index, tmp_path / "uv", "uv-floor").env()
    value = env["PIP_FIND_LINKS"]
    assert len(value.split()) == 1
    assert path_of_file_uri(value) == wheelhouse


def test_a_server_diagnostic_is_read_as_the_property_it_is() -> None:
    """``stderr_text`` is a string property: a call of it would hide the diagnostic it reports."""
    called = [
        f"{path.name}:{node.lineno}"
        for path in sorted((REPO_ROOT / "tests" / "docs").glob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "stderr_text"
    ]
    assert not called, f"stderr_text is called in: {called}"


#: The functions that find a tool for a case to run.
_TOOL_RESOLVERS = frozenset({"resolve_system_tool", "resolve_node_tool", "resolve_in_environment"})


def test_no_case_asserts_a_tool_it_does_not_run() -> None:
    """A tool that is looked up only to be asserted present can fail a case for the wrong reason."""
    unused = []
    for path in sorted((REPO_ROOT / "tests" / "docs").glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            statement = node.test if isinstance(node, ast.Assert) else getattr(node, "value", None)
            if (
                isinstance(node, ast.Assert | ast.Expr)
                and isinstance(statement, ast.Call)
                and isinstance(statement.func, ast.Name)
                and statement.func.id in _TOOL_RESOLVERS
            ):
                unused.append(f"{path.name}:{node.lineno}")
    assert not unused, f"a tool is resolved and the result is dropped: {unused}"


def _fake_interpreter(directory: Path, report: dict[str, object]) -> Path:
    """An executable that answers the probe with a fixed report, as an interpreter would."""
    binary = directory / "bin"
    binary.mkdir(parents=True)
    python = binary / "python"
    python.write_text(f"#!/bin/sh\ncat <<'EOF'\n{json.dumps(report)}\nEOF\n", encoding="utf-8")
    python.chmod(0o755)
    return python


def _report(prefix: Path, site: Path, location: Path | None) -> dict[str, object]:
    return {
        "prefix": str(prefix),
        "purelib": str(site),
        "scripts": str(prefix / "bin"),
        "versions": {"engrava-mcp": "9"},
        "locations": {"engrava-mcp": None if location is None else str(location)},
        "cache_tag": "cpython-312",
        "magic": "cb0d0d0a",
    }


def test_a_probe_is_accepted_only_for_the_environment_the_case_built(tmp_path: Path) -> None:
    """A report whose prefix, site directory and distribution lie elsewhere is not the case's."""
    env = hermetic_env(tmp_path / "home")
    inside = tmp_path / "case" / "environment"
    site = inside / "lib" / "python3.12" / "site-packages"
    python = _fake_interpreter(inside, _report(inside, site, site))
    found = probe(python, ["engrava-mcp"], env, tmp_path)
    assert_in_environment(found, python, ["engrava-mcp"])

    outside = tmp_path / "outside"
    other_site = outside / "lib" / "python3.12" / "site-packages"
    elsewhere = probe(
        _fake_interpreter(tmp_path / "case" / "other", _report(outside, other_site, other_site)),
        ["engrava-mcp"],
        env,
        tmp_path,
    )
    expected = tmp_path / "case" / "other" / "bin" / "python"
    with pytest.raises(AssertionError, match="reports the prefix"):
        assert_in_environment(elsewhere, expected, ["engrava-mcp"])

    wrong_site = _fake_interpreter(
        tmp_path / "case" / "third", _report(tmp_path / "case" / "third", other_site, other_site)
    )
    third = probe(wrong_site, ["engrava-mcp"], env, tmp_path)
    with pytest.raises(AssertionError, match="is outside"):
        assert_in_environment(third, wrong_site, ["engrava-mcp"])

    inside_site = tmp_path / "case" / "fourth" / "lib" / "python3.12" / "site-packages"
    fourth_python = _fake_interpreter(
        tmp_path / "case" / "fourth", _report(tmp_path / "case" / "fourth", inside_site, other_site)
    )
    fourth = probe(fourth_python, ["engrava-mcp"], env, tmp_path)
    with pytest.raises(AssertionError, match="is located in"):
        assert_in_environment(fourth, fourth_python, ["engrava-mcp"])


def test_a_heavy_tree_left_under_case_tree_is_found_and_a_symlink_to_one_is_not(
    case_tree: Path,
) -> None:
    """``node_modules``, a venv, a cache or a repository is listed; a symlink to one is not."""
    (case_tree / "work" / "node_modules" / "pkg").mkdir(parents=True)
    (case_tree / "work" / "venv").mkdir()
    (case_tree / "work" / "home" / "npm-cache").mkdir(parents=True)
    (case_tree / "work" / "repository" / ".git").mkdir(parents=True)
    (case_tree / "work" / "linked").mkdir()
    (case_tree / "work" / "linked" / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    (case_tree / "lint").mkdir()
    (case_tree / "lint" / "node_modules").symlink_to(case_tree / "work" / "node_modules")
    (case_tree / "plain").mkdir()
    assert leftover_trees(case_tree) == [
        "work/home/npm-cache",
        "work/node_modules",
        "work/repository/.git",
        "work/venv",
    ]


_LEAVES = """\
def test_leaves_its_modules(tmp_path):
    (tmp_path / "clone" / "node_modules").mkdir(parents=True)


def test_leaves_a_repository(tmp_path):
    (tmp_path / "repository" / ".git").mkdir(parents=True)


def test_builds_in_its_own_tree(case_tree):
    (case_tree / "clone" / "node_modules").mkdir(parents=True)
    (case_tree / "repository" / ".git").mkdir(parents=True)
"""


def test_a_case_that_leaves_a_heavy_tree_under_tmp_path_errors_and_one_in_case_tree_does_not(
    case_tree: Path,
) -> None:
    """The documentation conftest checks every case, and ``case_tree`` is removed after it.

    The child pytest keeps its own temporary directories inside this case's tree, so what it
    creates is removed with the case and none of it is left in the temporary base of the host.
    """
    (case_tree / "test_leaves.py").write_text(_LEAVES, encoding="utf-8")
    base = case_tree / "child-basetemp"
    env = hermetic_env(case_tree / "home", {"PYTHONPATH": str(REPO_ROOT)})
    ran = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.docs.conftest",
            "-p",
            "no:cacheprovider",
            "-q",
            f"--basetemp={base}",
            str(case_tree / "test_leaves.py"),
        ],
        cwd=case_tree,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert "the case left ['clone/node_modules'] under its tmp_path" in ran.stdout
    assert "the case left ['repository/.git'] under its tmp_path" in ran.stdout
    assert "3 passed, 2 errors" in ran.stdout
    assert [path.name for path in base.glob("test_leaves_its_modules*")], "the child's tree is here"


def test_a_read_only_tree_is_repaired_and_removed_and_a_failure_to_remove_is_raised(
    monkeypatch: pytest.MonkeyPatch, case_tree: Path
) -> None:
    """A locked directory does not leave the tree behind; a removal that cannot work is an error.

    The failure is injected below ``shutil.rmtree``, at the ``os`` call that removes the tree's
    top directory, so the real ``rmtree`` runs both times and a retry that ignores its errors
    returns normally and fails this case.
    """
    with temporary_tree() as locked_root:
        (locked_root / "locked" / "inner").mkdir(parents=True)
        (locked_root / "locked" / "inner" / "file").write_text("x", encoding="utf-8")
        (locked_root / "locked" / "inner").chmod(0o500)
        (locked_root / "locked").chmod(0o500)
    assert not locked_root.exists(), "the repaired tree is removed"

    stuck = case_tree / "stuck"
    (stuck / "inner").mkdir(parents=True)
    (stuck / "inner" / "file").write_text("x", encoding="utf-8")
    real_rmdir = os.rmdir

    def refusing(path: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - os.rmdir's own
        if os.fspath(path) == str(stuck):
            raise PermissionError(errno.EACCES, "simulated")
        real_rmdir(path, *args, **kwargs)

    try:
        monkeypatch.setattr(os, "rmdir", refusing)
        with pytest.raises(PermissionError, match="simulated"):
            remove_tree(stuck)
        assert stuck.is_dir(), "the tree whose removal failed is still there"
    finally:
        monkeypatch.undo()
        remove_tree(stuck)


def test_repairing_a_tree_for_removal_leaves_the_mode_of_a_file_another_name_shares(
    tmp_path: Path,
) -> None:
    """Removing a clone does not change a file that the checkout it came from also names.

    A clone made with ``git clone`` can hold hard links to the object files of its source. The
    tree here has a read-only directory with a read-only file, and that file has a second name
    outside the tree. Removal needs the directory repaired and not the file, so the second name
    keeps its mode and its content.
    """
    source = tmp_path / "checkout"
    source.mkdir()
    outside = source / "pack.dat"
    outside.write_text("shared", encoding="utf-8")
    outside.chmod(0o444)
    clone = tmp_path / "clone"
    objects = clone / "objects"
    objects.mkdir(parents=True)
    os.link(outside, objects / "pack.dat")
    objects.chmod(0o500)
    clone.chmod(0o500)
    assert outside.stat().st_nlink == 2, "the file has a second name inside the tree"

    remove_tree(clone)

    assert not clone.exists(), "the tree is removed"
    assert stat.S_IMODE(outside.stat().st_mode) == 0o444, "the other name keeps its mode"
    assert outside.read_text(encoding="utf-8") == "shared"
    assert outside.stat().st_nlink == 1, "only the name inside the tree was removed"


def _interpreters_that_print(
    monkeypatch: pytest.MonkeyPatch, prints: dict[Path, list[str]]
) -> list[list[str]]:
    """Replace the child ``import_probe`` starts by what an interpreter at each path would print.

    The probe only reads the child's exit status and output, so the child's result is substituted
    and nothing is executed. The commands it was asked to run are returned, to say which
    interpreter was started.
    """
    started: list[list[str]] = []

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        started.append(list(argv))
        output = "\n".join(prints[Path(argv[0])]) + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=output, stderr="")

    monkeypatch.setattr(install_support.subprocess, "run", run)
    return started


def test_an_import_is_credited_only_to_a_module_that_lies_in_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The module's path is normalised and compared with the environment's own prefix."""
    env = hermetic_env(tmp_path / "home")
    environment = tmp_path / "case" / "environment"
    escaping = tmp_path / "case" / "escaping"
    other = tmp_path / "case" / "other"
    renamed = tmp_path / "case" / "renamed"
    inside = f"{environment}/lib/python3.12/site-packages/engrava/__init__.py"
    python = {name: name / "bin" / "python" for name in (environment, escaping, other, renamed)}
    started = _interpreters_that_print(
        monkeypatch,
        {
            python[environment]: ["engrava", inside, str(environment)],
            python[escaping]: [
                "engrava",
                f"{escaping}/../../outside/engrava/__init__.py",
                str(escaping),
            ],
            python[other]: ["engrava", inside, str(environment)],
            python[renamed]: ["not_engrava", inside, str(renamed)],
        },
    )
    import_probe(python[environment], "import engrava", env, tmp_path)
    assert [argv[0] for argv in started] == [str(python[environment])]

    with pytest.raises(AssertionError, match="lies outside"):
        import_probe(python[escaping], "import engrava", env, tmp_path)

    with pytest.raises(AssertionError, match="reports the prefix"):
        import_probe(python[other], "import engrava", env, tmp_path)

    with pytest.raises(AssertionError):
        import_probe(python[renamed], "import engrava", env, tmp_path)


def test_bytecode_counts_only_when_the_target_interpreter_can_use_it(tmp_path: Path) -> None:
    """A cache file of another interpreter or version is not the module's bytecode here."""
    package = tmp_path / "engrava_mcp"
    (package / "__pycache__").mkdir(parents=True)
    (package / "sub" / "__pycache__").mkdir(parents=True)
    magic = importlib.util.MAGIC_NUMBER
    tag = sys.implementation.cache_tag
    for name in ("server", "other", "wrong_tag", "wrong_magic", "absent"):
        (package / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
    (package / "sub" / "inner.py").write_text("x = 1\n", encoding="utf-8")
    cache = package / "__pycache__"
    (cache / f"server.{tag}.pyc").write_bytes(magic + b"\0" * 12)
    (cache / "other.cpython-39.pyc").write_bytes(magic + b"\0" * 12)
    (cache / f"wrong_tag.{tag}x.pyc").write_bytes(magic + b"\0" * 12)
    (cache / f"wrong_magic.{tag}.pyc").write_bytes(b"\x61\x0d\x0d\x0a" + b"\0" * 12)
    (package / "sub" / "__pycache__" / f"inner.{tag}.pyc").write_bytes(magic + b"\0" * 12)
    sources, compiled = bytecode_modules(package, cache_tag=tag, magic=magic.hex())
    assert sources == {"server", "other", "wrong_tag", "wrong_magic", "absent", "sub/inner"}
    assert compiled == {"server", "sub/inner"}
    py_compile.compile(str(package / "absent.py"), doraise=True)
    _sources, after = bytecode_modules(package, cache_tag=tag, magic=magic.hex())
    assert "absent" in after, "a file this interpreter compiles is bytecode for it"
