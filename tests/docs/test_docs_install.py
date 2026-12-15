"""The install layer: every install and launch command the documents give, run for real.

Each case runs from a working directory of its own with an environment built from an allowlist,
against one immutable local index (see :mod:`tests.docs.install_support`), once per uv version:
the documented floor and a pinned newest. A case extracts its commands from the documents by
registry reference, requires the approved argument vector, runs it unchanged, and then asserts the
outcome a reader relies on: the server answers ``initialize`` and reports the checkout's version,
and the environment the command named holds the staged builds (a content check in both directions
against the staged wheels). What uv and pip do on upgrade, cache, index choice and the PyTorch
routes is outside this layer.

The cases need the provisioned uv binaries and the paired engrava (see ``install_support``); a
missing one fails the case, it never skips it.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from packaging.requirements import Requirement

from tests.docs.harness import McpProcess
from tests.docs.install_support import (
    REPO_ROOT,
    UV_VERSIONS,
    Case,
    Index,
    Probe,
    assert_in_environment,
    build_index,
    bytecode_modules,
    check_provenance,
    import_probe,
    make_venv,
    normalized,
    path_of_file_uri,
    probe,
    provisioned_uv,
    uvx_environment,
)
from tests.docs.registry import commands_of, example, repo_registry
from tests.docs.support import (
    adapt_placeholder,
    json_fence,
    pyproject,
    validate_client_entry,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

pytestmark = [pytest.mark.external, pytest.mark.slow]

PACKAGE = "engrava-mcp"
LIBRARY = "engrava"


def _project() -> dict[str, Any]:
    """The ``[project]`` table of the checkout."""
    project = pyproject()["project"]
    assert isinstance(project, dict)
    return project


@pytest.fixture(scope="session")
def index(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Index]:
    """Build the controlled index once, before any case, and remove it when the session ends."""
    root = tmp_path_factory.mktemp("docs-index")
    try:
        yield build_index(root, provisioned_uv("uv-newest"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(params=list(UV_VERSIONS))
def case(request: pytest.FixtureRequest, index: Index, tmp_path: Path) -> Iterator[Case]:
    """One case: a working tree of its own, deleted when the case ends."""
    label = str(request.param)
    working = Case(tmp_path / "case", index, provisioned_uv(label), label)
    working.root.mkdir()
    try:
        yield working
    finally:
        shutil.rmtree(working.root, ignore_errors=True)


def _resolve(argv0: str, env: Mapping[str, str], directory: Path) -> str:
    """Resolve a documented command word on the case ``PATH`` and require where it resolves to."""
    found = shutil.which(argv0, path=env["PATH"])
    assert found is not None, f"{argv0!r} is not on the case PATH {env['PATH']}"
    assert Path(found).parent == directory, f"{argv0!r} resolves to {found}, not into {directory}"
    return found


def _run(
    case: Case, argv: Sequence[str], env: Mapping[str, str], directory: Path, **kwargs: bool
) -> subprocess.CompletedProcess[str]:
    """Run a documented command unchanged, its first word resolved into the expected directory."""
    return case.run([_resolve(argv[0], env, directory), *argv[1:]], env, **kwargs)


def _probe(python: Path, names: Sequence[str], env: Mapping[str, str], root: Path) -> Probe:
    """Probe an environment's interpreter and require the report to be about that environment."""
    found = probe(python, names, env, root)
    assert_in_environment(found, python, names)
    return found


def _provenance(case: Case, python: Path, env: Mapping[str, str], names: Sequence[str]) -> None:
    """Check each named distribution of an environment against its staged wheel."""
    wheels = {PACKAGE: case.index.mcp_wheel, LIBRARY: case.index.engrava_wheel}
    found = _probe(python, names, env, case.root)
    for name in names:
        assert found.versions[name] is not None, f"{name} is not installed in {found.prefix}"
        staged_version = wheels[name].name.split("-")[1]
        assert found.versions[name] == staged_version, (
            f"{name} {found.versions[name]} is not the staged {staged_version}"
        )
        check_provenance(
            wheels[name],
            found.purelib,
            found.scripts,
            installer_files=repo_registry().installer_files.get(case.label, []),
        )


def _answers_initialize(
    argv: Sequence[str], env: Mapping[str, str], cwd: Path, *, checkout_version: bool = True
) -> None:
    """Start the command as a server, require an ``initialize`` answer, and end it."""
    with McpProcess(list(argv), env, cwd) as server:
        result = server.initialize()
        assert result["serverInfo"]["name"]
        if checkout_version:
            assert result["serverInfo"]["version"] == _project()["version"], result["serverInfo"]
        assert server.close() == 0, server.stderr_text


def test_uv_reads_the_local_index_offline(case: Case) -> None:
    """The first case: uv resolves the staged builds from the file index with no network."""
    env = case.env()
    compiled = subprocess.run(  # noqa: S603
        [str(case.uv), "pip", "compile", "--no-header", "--no-annotate", "-"],
        env=env,
        cwd=case.root,
        input=PACKAGE,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    pins = {
        line.split("==")[0]: line.split("==")[1]
        for line in compiled.stdout.splitlines()
        if "==" in line
    }
    assert pins[PACKAGE] == _project()["version"]
    assert pins[LIBRARY] == case.index.engrava_wheel.name.split("-")[1]


def test_recommended_install_compiles_bytecode_and_the_tool_launches(case: Case) -> None:
    """``uv tool install --compile-bytecode`` leaves bytecode for every module and a tool."""
    assert commands_of("R1") == ["R1.c1", "R1.c2"], (
        "the block holds exactly the install and the launch"
    )
    install = example("R1.c1").argv
    launch = example("R1.c2").argv
    env = case.env(leading=[case.tool_bin])
    _run(case, install, env, case.uv.parent)

    tool_python = case.root / "tools" / PACKAGE / "bin" / "python"
    site = next((case.root / "tools" / PACKAGE).glob("lib/python*/site-packages"))
    interpreter = _probe(tool_python, [PACKAGE], env, case.root)
    sources, compiled = bytecode_modules(
        site / "engrava_mcp", cache_tag=interpreter.cache_tag, magic=interpreter.magic
    )
    assert sources, "the installed package has no modules"
    assert sources <= compiled, (
        f"modules without bytecode right after the install: {sorted(sources - compiled)}"
    )

    _provenance(case, tool_python, env, [PACKAGE, LIBRARY])
    _answers_initialize(
        [_resolve(launch[0], env, case.tool_bin), *launch[1:]], env, case.root / "launch"
    )
    import_probe(tool_python, "import engrava", env, case.root)

    printed = _run(case, example("I19").argv, env, case.uv.parent).stdout.strip()
    assert Path(printed) == case.tool_bin
    assert (Path(printed) / launch[0]).is_file()

    _run(case, example("I5.tool").argv, env, case.uv.parent)
    _provenance(case, tool_python, env, [PACKAGE, LIBRARY])


def _engrava_in_the_declared_range(case: Case, python: Path, env: Mapping[str, str]) -> None:
    """The installed ``engrava`` satisfies the one plain engrava requirement of the package."""
    plain = [
        requirement
        for requirement in map(Requirement, _project()["dependencies"])
        if normalized(requirement.name) == LIBRARY and not requirement.extras
    ]
    assert len(plain) == 1, plain
    installed = _probe(python, [LIBRARY], env, case.root).versions[LIBRARY]
    assert installed is not None, "engrava is not installed"
    assert plain[0].specifier.contains(installed), f"engrava {installed} is outside {plain[0]}"


def _pip_install(case: Case, ref: str) -> tuple[Path, dict[str, str]]:
    """Make a fresh venv, run the documented ``pip install`` of a reference in it, check the result.

    Returns:
        The venv's ``bin`` directory and the case environment that leads with it.

    """
    venv_bin = make_venv(case)
    env = case.env(leading=[venv_bin])
    _run(case, example(ref).argv, env, venv_bin)
    _provenance(case, venv_bin / "python", env, [PACKAGE, LIBRARY])
    return venv_bin, env


@pytest.mark.parametrize("ref", ["I2", "I9.pip"])
def test_pip_install_gives_a_working_environment(ref: str, case: Case) -> None:
    """``pip install engrava-mcp`` installs the staged builds and ``engrava`` in its range."""
    venv_bin, env = _pip_install(case, ref)
    assert (
        "Installing `engrava-mcp` also installs the `engrava` library" in example("I38.after").text
    )
    _answers_initialize([_resolve(PACKAGE, env, venv_bin)], env, case.root / "launch")
    import_probe(venv_bin / "python", "import engrava", env, case.root)
    _engrava_in_the_declared_range(case, venv_bin / "python", env)


def test_the_pip_upgrade_command_keeps_the_staged_builds(case: Case) -> None:
    """The documented pip upgrade command, after the install, leaves the staged builds."""
    venv_bin, env = _pip_install(case, "I2")
    python = venv_bin / "python"
    _run(case, example("I5.pip").argv, env, venv_bin)
    _provenance(case, python, env, [PACKAGE, LIBRARY])
    _answers_initialize([_resolve(PACKAGE, env, venv_bin)], env, case.root / "launch-upgraded")


def test_pip_install_of_the_library_installs_no_server(case: Case) -> None:
    """``pip install engrava`` gives the importable library and no ``engrava-mcp`` command."""
    venv_bin = make_venv(case)
    env = case.env(leading=[venv_bin])
    _run(case, example("I8").argv, env, venv_bin)
    _provenance(case, venv_bin / "python", env, [LIBRARY])
    import_probe(venv_bin / "python", "import engrava", env, case.root)
    assert not (venv_bin / PACKAGE).exists()
    assert _probe(venv_bin / "python", [PACKAGE], env, case.root).versions[PACKAGE] is None


def _uvx_case(
    case: Case, argv: Sequence[str], env: Mapping[str, str], extra_names: Sequence[str] = ()
) -> Path:
    """Run a documented ``uvx`` command as a server from a fresh cache; return its interpreter."""
    assert not case.cache.exists(), "a uvx case starts from a fresh cache"
    _answers_initialize(
        [_resolve(argv[0], env, case.uv.parent), *argv[1:]], env, case.root / "launch"
    )
    environment = uvx_environment(case.cache)
    python = environment / "bin" / "python"
    _provenance(case, python, env, [PACKAGE, LIBRARY])
    for name in extra_names:
        assert _probe(python, [name], env, case.root).versions[name] is not None, (
            f"{name} is not in {environment}"
        )
    return python


def test_uvx_runs_the_server_from_a_fresh_cache(case: Case) -> None:
    """``uvx engrava-mcp`` answers ``initialize``; its environment holds the staged builds only.

    The default install does not hold the local embedding extra: neither ``huggingface_hub`` nor
    ``sentence-transformers`` is in it.
    """
    env = case.env()
    python = _uvx_case(case, example("I9.uvx").argv, env)
    absent = ["huggingface_hub", "sentence-transformers"]
    versions = _probe(python, absent, env, case.root).versions
    assert [versions[name] for name in absent] == [None, None]


def test_uvx_refresh_runs_the_server_from_the_staged_index(case: Case) -> None:
    """``uvx --refresh engrava-mcp`` answers ``initialize``; uv refuses ``UV_OFFLINE`` with it.

    This is the one install case that runs without ``UV_OFFLINE``. The upgrade paragraph repeats
    the command twice; those occurrences are compared with this one's argv by the command tests.
    """
    env = case.env(offline=False)
    assert "UV_OFFLINE" not in env
    _uvx_case(case, example("I5.uvx").argv, env)


def test_the_uvx_client_entry_starts_the_server(case: Case) -> None:
    """The opening client entry, launched as a client launches it, answers ``initialize``.

    The paragraph above it says the command downloads ``engrava-mcp`` on first use and runs it
    with no separate install step: the entry's ``uvx`` launch, from a fresh cache, does that.
    """
    paragraph = example("I35.uvx").text
    assert "which downloads `engrava-mcp` on first use and runs it" in paragraph
    members = json_fence(example("R11"))["mcpServers"]["engrava"]
    entry = validate_client_entry(members, vscode=False)
    assert [entry.command, *entry.args] == example("I9.uvx").argv
    placeholder = example("R11.path").text
    database = case.root / "memory.db"
    adapted = adapt_placeholder(entry, placeholder, str(database))
    env = {**case.env(), **adapted.env}
    assert not case.cache.exists(), "a uvx case starts from a fresh cache"
    _answers_initialize(
        [_resolve(entry.command, env, case.uv.parent), *entry.args], env, case.root / "launch"
    )
    _provenance(case, uvx_environment(case.cache) / "bin" / "python", env, [PACKAGE, LIBRARY])


def _activation_checks(copy: Path, venv: Path) -> str:
    """Shell lines that stop the script unless the activation took effect.

    They run between the documented activation line and the documented install line, under
    ``bash -e``, so a wrong environment is reported before anything is installed into it. Each
    path is compared as text, without following symlinks.
    """
    checks = {
        "VIRTUAL_ENV": ('"$VIRTUAL_ENV"', str(venv)),
        "sys.prefix of python": (
            "\"$(python -c 'import sys; print(sys.prefix)')\"",
            str(venv),
        ),
        "command -v python": ('"$(command -v python)"', str(venv / "bin" / "python")),
        "command -v pip": ('"$(command -v pip)"', str(venv / "bin" / "pip")),
        "working directory": ('"$PWD"', str(copy)),
    }
    return "\n".join(
        f"[ {actual} = {shlex.quote(expected)} ] || "
        f"{{ echo {shlex.quote(f'activation check failed: {label}')} >&2; exit 1; }}"
        for label, (actual, expected) in checks.items()
    )


def _bash(script: str, env: Mapping[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run a script with ``bash -e`` from a directory."""
    bash = shutil.which("bash", path=env["PATH"])
    assert bash is not None
    result = subprocess.run(  # noqa: S603
        [bash, "-e", "-c", script],
        env=dict(env),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert result.returncode == 0, (
        f"{script}\n-> {result.returncode}\n{result.stdout}\n{result.stderr}"
    )
    return result


def test_contributor_setup_creates_an_activated_environment_with_the_dev_extra(case: Case) -> None:
    """The setup block, run in a copy of the checkout, activates its venv and installs ``[dev]``."""
    assert commands_of("C1") == ["C1.clone", "C1.cd", "C1.venv", "C1.source", "C1.ps1", "C1.pip"]
    clone = example("C1.clone").argv
    directory = clone[2].removesuffix(".git").rsplit("/", 1)[1]
    lines = {ref: example(ref).raw for ref in ("C1.cd", "C1.venv", "C1.source", "C1.pip")}
    for ref in ("C1.cd", "C1.venv", "C1.source", "C1.pip"):
        assert example(ref).argv, ref
    assert example("C1.cd").argv == ["cd", directory]
    assert example("C1.source").annotation == example("C1.source").entry.approved["annotation"]

    copy = case.root / directory
    shutil.copytree(
        REPO_ROOT,
        copy,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv",
            "venv",
            "node_modules",
            "__pycache__",
            "*.egg-info",
            "build",
            "dist",
            ".mypy_cache",
            ".ruff_cache",
            ".pytest_cache",
        ),
    )
    bootstrap = case.root / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / "python").symlink_to(sys.executable)
    env = case.env(leading=[bootstrap])
    venv = copy / ".venv"
    script = "\n".join(
        [
            lines["C1.cd"],
            lines["C1.venv"],
            lines["C1.source"],
            _activation_checks(copy, venv),
            lines["C1.pip"],
        ]
    )
    _bash(script, env, case.root)

    venv_python = venv / "bin" / "python"
    declared = [Requirement(text) for text in _project()["optional-dependencies"]["dev"]]
    names = [
        normalized(requirement.name)
        for requirement in declared
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""})
    ]
    assert "pytest-cov" in names
    found = _probe(
        venv_python, [PACKAGE, LIBRARY, *names], case.env(leading=[venv / "bin"]), case.root
    )
    missing = [name for name in names if found.versions[name] is None]
    assert not missing, f"dev distributions that are not installed in .venv: {missing}"
    direct = json.loads(
        (
            found.purelib
            / f"{PACKAGE.replace('-', '_')}-{_project()['version']}.dist-info"
            / "direct_url.json"
        ).read_text(encoding="utf-8")
    )
    assert direct["dir_info"]["editable"] is True
    assert path_of_file_uri(direct["url"]) == copy
    _provenance_editable(case, venv_python, case.env(leading=[venv / "bin"]))


def _provenance_editable(case: Case, python: Path, env: Mapping[str, str]) -> None:
    """The editable ``engrava-mcp`` by its record and ``engrava`` as the staged build."""
    found = _probe(python, [PACKAGE, LIBRARY], env, case.root)
    check_provenance(case.index.mcp_wheel, found.purelib, found.scripts, editable=True)
    check_provenance(
        case.index.engrava_wheel,
        found.purelib,
        found.scripts,
        installer_files=repo_registry().installer_files.get(case.label, []),
    )
