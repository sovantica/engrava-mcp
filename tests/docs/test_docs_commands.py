"""Bindings for the install, launch and development commands, checked as text.

These tests read each documented command through its registry reference and check what can be
checked without installing anything: the approved argument vector, the labels that tell the
reader which command to use (a table's header cells, a row's label cell, a fence comment), the
extras against ``pyproject.toml``, and the development commands against the CI steps they stand
for. The install layer runs the same commands for real.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from typing import TYPE_CHECKING

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from engrava_mcp.config import DB_PATH_ENV_VAR
from tests.docs.harness import hermetic_env
from tests.docs.registry import (
    REPO_ROOT,
    cell_key_of,
    commands_of,
    example,
    repo_discoveries,
    repo_registry,
)
from tests.docs.support import (
    ENGRAVA_EXTRA_OF,
    assert_same_row,
    compatibility_rows,
    console_script,
    documented_example,
    engrava_requirement,
    import_statement,
    in_migration_table,
    json_fence,
    migration_example,
    pyproject,
    use_documents,
    validate_client_entry,
    with_cell,
    workflow,
)

if TYPE_CHECKING:
    from pathlib import Path


# ----- the first command of the recommended install ----------------------------------------------


def test_the_compile_option_is_the_one_option_of_the_recommended_install() -> None:
    """The first command parses as ``uv tool install [options] <package>`` with one option."""
    argv = example("R1.c1").argv
    assert argv[:3] == ["uv", "tool", "install"]
    options = [word for word in argv[3:] if word.startswith("-")]
    packages = [word for word in argv[3:] if not word.startswith("-")]
    option = example("I3")
    assert option.text == option.entry.approved == "--compile-bytecode"
    assert options == [option.text]
    assert packages == [pyproject()["project"]["name"]]
    assert example("R1.c1").annotation == example("R1.c1").entry.approved["annotation"]
    assert example("R1.c2").argv == [console_script()]
    assert example("R1.c2").annotation == example("R1.c2").entry.approved["annotation"]


def test_the_import_statement_is_exactly_one_import_of_the_library() -> None:
    """``import engrava`` is one plain import statement of the engrava module."""
    assert import_statement(example("I4")) == "import engrava"


# ----- the one-liner of the opening section -----------------------------------------------------


def test_the_claude_code_one_liner_names_the_scope_the_database_and_the_launch() -> None:
    """The one command adds the server for every project, on the variable the server reads.

    The command is read from the document and is not run: running it needs the Claude Code CLI.
    It has the form ``claude mcp add --scope S NAME -e VARIABLE=VALUE -- LAUNCH``. The name stands
    before ``-e``, whose values run on until the next option, and the launch is what follows
    ``--``. The variable is the one the server reads, the value is the placeholder that the client
    entry below the command holds too, and the launch is the one the opening section documents.
    """
    assert commands_of("R10") == ["R10.c1"], "the block holds the one command and no other"
    assert example("R10").item.language == "bash"
    argv = example("R10.c1").argv
    assert argv[:3] == ["claude", "mcp", "add"]
    assert "--" in argv, f"the command does not separate the launch with '--': {argv}"
    separator = argv.index("--")
    options, launch = argv[3:separator], argv[separator + 1 :]
    assert len(options) == 5, f"expected --scope S NAME -e VARIABLE=VALUE before '--': {options}"
    scope_option, scope, name, env_option, assignment = options
    assert (scope_option, scope) == ("--scope", "user")
    assert env_option == "-e"
    variable, equals, value = assignment.partition("=")
    assert (variable, equals) == (DB_PATH_ENV_VAR, "=")

    placeholder = example("R11.path")
    assert placeholder.text == placeholder.entry.approved
    assert value == placeholder.text
    servers = json_fence(example("R11"))["mcpServers"]
    assert list(servers) == [name], f"the command adds {name!r}, the entry is {list(servers)}"
    entry = validate_client_entry(servers[name], vscode=False)
    assert dict(entry.env) == {variable: value}
    assert launch == example("I1").argv == [entry.command, *entry.args]


# ----- the three launch commands and the four extras -------------------------------------------


def test_the_launch_commands_carry_their_approved_labels() -> None:
    """Each launch command's annotation is its approved label, so swapping two labels fails."""
    for ref in ("R6.c1", "R6.c2", "R6.c3"):
        found = example(ref)
        assert found.annotation == found.entry.approved["annotation"], ref
    assert example("R6.c1").argv == [console_script()]
    assert example("R6.c2").argv == ["python", "-m", "engrava_mcp"]
    assert example("R6.c3").argv == ["python", "-m", "engrava_mcp.server"]


@pytest.mark.parametrize("ref", ["R7.c1", "R7.c2", "R7.c3", "R7.c4"])
def test_each_extra_command_names_an_extra_the_package_declares(ref: str) -> None:
    """The ``--from`` value is the package with exactly its approved extra, and nothing else."""
    assert ref in commands_of("R7"), f"{ref} is not a command of the R7 block"
    found = example(ref)
    approved = found.entry.approved
    documented = shlex_words(found.item.command.raw if found.item.command else "")
    assert documented == list(found.entry.argv or ()), f"{ref}: {documented}"
    script = console_script()
    assert documented[:2] == ["uvx", "--from"]
    assert documented[3:] == [script]
    requirement = Requirement(documented[2])
    assert canonicalize_name(requirement.name) == canonicalize_name(pyproject()["project"]["name"])
    assert requirement.extras == {approved["extra"]}
    assert str(requirement.specifier) == ""
    assert requirement.url is None
    assert requirement.marker is None
    assert approved["extra"] in pyproject()["project"]["optional-dependencies"]
    assert found.annotation == approved["annotation"], f"{ref}: the label does not match its extra"


def test_each_embedding_extra_adds_the_engrava_extra_of_the_same_provider() -> None:
    """``[hf]`` adds engrava's HuggingFace extra, ``[openai]`` its OpenAI one, and so on."""
    optional = pyproject()["project"]["optional-dependencies"]
    declared = {extra: engrava_requirement(optional[extra]).extras for extra in ENGRAVA_EXTRA_OF}
    assert declared == {extra: {engrava} for extra, engrava in ENGRAVA_EXTRA_OF.items()}


@pytest.mark.parametrize(
    ("requirements", "accepted"),
    [
        (["engrava[embeddings-openai]>=0.8,<0.9"], True),
        (["engrava[embeddings-openai]>=0.8,<0.9", "httpx>=0.27"], True),
        (["httpx>=0.27", "Engrava[embeddings-openai]>=0.8"], True),
        (["engrava[embeddings-openai]>=0.8; python_version >= '3'"], True),
        (["engrava[embeddings-openai]>=0.8; python_version < '3'"], False),
        (["engrava[embeddings-openai]>=0.8; python_version < '3'", "httpx"], False),
        (["engrava[embeddings-hf]>=0.8"], False),
        (["engrava[embeddings-openai]>=0.8", "engrava[embeddings-hf]>=0.8"], False),
        (["httpx>=0.27"], False),
    ],
    ids=[
        "plain",
        "with-another-dependency",
        "name-case",
        "marker-true",
        "marker-false",
        "marker-false-with-another",
        "wrong-extra",
        "two-applicable",
        "none",
    ],
)
def test_the_engrava_requirement_of_an_extra_is_found_by_name_and_marker(
    requirements: list[str], accepted: bool
) -> None:
    """Another dependency beside it is fine; a requirement off on every Python is not one."""
    if accepted:
        assert engrava_requirement(requirements).extras == {"embeddings-openai"}
        return
    with pytest.raises(AssertionError):
        assert engrava_requirement(requirements).extras == {"embeddings-openai"}


def shlex_words(raw: str) -> list[str]:
    """Split a documented command line into its words."""
    import shlex

    return shlex.split(raw)


# ----- the labels of the tables that say which command to use -----------------------------------


def _texts(*refs: str) -> list[str]:
    """The documented text of several items, each checked against its approved text first."""
    texts = []
    for ref in refs:
        found = example(ref)
        approved = found.entry.approved
        assert found.text == approved, f"{ref}: {found.text!r} is not the approved {approved!r}"
        texts.append(found.text)
    return texts


def test_each_route_cell_names_the_command_in_its_row() -> None:
    """In the route table every route label sits beside its own command, headers included."""
    assert _texts("I9.rh1", "I9.rh2") == ["Install route", "Command"]
    pairs = {
        "I9.route.pip": "I5.pip",
        "I9.route.tool": "I5.tool",
        "I9.route.uvx": "I5.uvx",
    }
    for label, command in pairs.items():
        assert_same_row(label, command)
    assert _texts("I9.route.pip", "I9.route.tool", "I9.route.uvx") == [
        "pip",
        "uv tool install",
        "uvx",
    ]
    assert example("I5.pip").argv[0] == "pip"
    assert example("I5.tool").argv[:3] == ["uv", "tool", "upgrade"]
    assert example("I5.uvx").argv[0] == "uvx"


def test_a_cell_that_says_more_than_the_span_a_binding_reads_fails_the_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A binding reads the whole cell: a label or a range that reverses its span's meaning fails."""
    route_cell = cell_key_of(example("I9.route.pip").item.key)
    range_cell = cell_key_of(example("I0.r3.range").item.key)
    assert route_cell is not None
    assert range_cell is not None
    reversed_label = with_cell("README.md", route_cell, "Every route except `pip`")
    use_documents(monkeypatch, {"README.md": reversed_label})
    with pytest.raises(AssertionError, match="its table cell"):
        example("I9.route.pip")
    with pytest.raises(AssertionError, match="its table cell"):
        test_each_route_cell_names_the_command_in_its_row()
    monkeypatch.undo()
    reversed_range = with_cell("README.md", range_cell, "anything except `>=0.7,<0.8`")
    use_documents(monkeypatch, {"README.md": reversed_range})
    with pytest.raises(AssertionError, match="its table cell"):
        example("I0.r3.range")
    with pytest.raises(AssertionError, match="its table cell"):
        compatibility_rows()


def test_every_example_of_the_migration_table_is_read_after_its_ordered_header_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated or swapped headers fail every read of an example of the table, in either column."""
    refs = [
        entry.ref
        for entry in repo_registry().entries
        if entry.ref and in_migration_table(entry.ref)
    ]
    assert {"I9.after.pip", "I9.after.uvx", "I11.after.cmd", "I11.after.json"} <= set(refs)
    for ref in refs:
        assert documented_example(ref).entry.ref == ref
    assert documented_example("I2").entry.ref == "I2", "an example outside the table passes through"
    first = example("I11.h1").item.key
    second = example("I11.h2").item.key
    after_after = with_cell("README.md", first, "After")
    use_documents(monkeypatch, {"README.md": after_after})
    for ref in refs:
        with pytest.raises(AssertionError, match="header"):
            documented_example(ref)
    monkeypatch.undo()
    use_documents(monkeypatch, {"README.md": with_cell("README.md", first, "After")})
    use_documents(monkeypatch, {"README.md": with_cell("README.md", second, "Before")})
    for ref in refs:
        with pytest.raises(AssertionError, match="header"):
            documented_example(ref)


def test_each_goal_cell_names_the_commands_in_its_row() -> None:
    """In the package table each goal sits beside its own commands, headers included."""
    assert _texts("I9.gh1", "I9.gh2") == ["Goal", "Install"]
    assert_same_row("I9.goal.api", "I8")
    assert_same_row("I9.goal.server", "I9.uvx", "I9.pip")
    assert _texts("I9.goal.api", "I9.goal.server") == [
        "Build on the Engrava Python API (memory DB in your own code)",
        "Run Engrava as a memory server for an MCP client",
    ]
    assert example("I8").argv == ["pip", "install", "engrava"]
    assert example("I9.uvx").argv == example("I1").argv == ["uvx", "engrava-mcp"]
    assert example("I9.pip").argv == example("I2").argv == ["pip", "install", "engrava-mcp"]


def test_the_migration_commands_repeat_the_install_commands() -> None:
    """The After cell of the migration table gives the same two commands as the table above."""
    assert migration_example("I9.after.pip").argv == example("I2").argv
    assert migration_example("I9.after.uvx").argv == example("I1").argv
    assert_same_row("I9.after.pip", "I9.after.uvx")


def test_the_upgrade_spans_repeat_the_commands_of_the_route_table() -> None:
    """Each command named in the prose is the one the route table gives, token for token."""
    assert example("I6.upg").argv == ["pip", "install", "-U", "engrava-mcp"]
    assert example("I6.check").argv == ["pip", "check"]
    assert example("I6.counter").text == "pip install -U engrava"
    pip_command = example("I5.pip").argv
    for ref in ("I6.strategy1", "I6.strategy2"):
        found = example(ref)
        assert found.text == found.entry.approved == "--upgrade-strategy eager"
        words = found.text.split()
        position = pip_command.index(words[0])
        assert pip_command[position : position + len(words)] == words, ref
    assert example("I19").argv == ["uv", "tool", "dir", "--bin"]


# ----- the development commands against CI ------------------------------------------------------


def _ci_command(job: str, step: str) -> list[str]:
    """Read the argument vector of one CI step (a single-line ``run``)."""
    steps = workflow("ci.yml")["jobs"][job]["steps"]
    named = [item for item in steps if item.get("name") == step]
    assert len(named) == 1, f"{job!r} has {len(named)} steps named {step!r}"
    run = named[0]["run"].strip()
    assert "\n" not in run, f"{job}/{step} is not a single command: {run!r}"
    import shlex

    return shlex.split(run)


@pytest.mark.parametrize("fence", ["R9", "C2", "C3", "C4", "C5"])
def test_development_commands_are_what_ci_runs(fence: str) -> None:
    """Each documented command is the CI step it stands for, plus only the arguments CI may add."""
    refs = commands_of(fence)
    assert refs, f"{fence} holds no registered command"
    mapped = []
    for ref in refs:
        found = example(ref)
        documented = found.argv
        step = found.entry.approved or {"job": "lint", "step": "Install dependencies", "extra": []}
        ci = _ci_command(step["job"], step["step"])
        mapped.append((step["job"], step["step"]))
        assert ci[0] == documented[0], f"{ref}: executable"
        if documented[0] in {"ruff", "pip"}:
            assert ci[1] == documented[1], f"{ref}: subcommand"
        # Each documented argument takes one occurrence in CI's command (so a repeated argument
        # counts); what is left over is what CI adds.
        extra = list(ci[1:])
        missing = []
        for word in documented[1:]:
            if word in extra:
                extra.remove(word)
            else:
                missing.append(word)
        assert not missing, f"{ref}: CI does not run {missing}: {ci}"
        assert extra == list(step["extra"]), f"{ref}: CI adds {extra}, allowed {step['extra']}"
        if documented[:2] == ["pip", "install"]:
            assert documented == ci, f"{ref}: the install command must match CI exactly"
    assert len(set(mapped)) == len(mapped), f"two documented lines stand for one CI step: {mapped}"


#: The commands each fence holds, in document order.
FENCE_COMMANDS = {
    "R1": ["R1.c1", "R1.c2"],
    "R6": ["R6.c1", "R6.c2", "R6.c3"],
    "R7": ["R7.c1", "R7.c2", "R7.c3", "R7.c4"],
    "R8": ["R8.c1", "R8.c2", "R8.c3", "R8.c4"],
    "R9": ["R9.c1", "R9.c2", "R9.c3", "R9.c4", "R9.c5"],
    "C1": ["C1.clone", "C1.cd", "C1.venv", "C1.source", "C1.ps1", "C1.pip"],
    "C2": ["C2.c1", "C2.c2"],
    "C3": ["C3.c1"],
    "C4": ["C4.c1"],
    "C5": ["C5.c1", "C5.c2", "C5.c3", "C5.c4"],
}


@pytest.mark.parametrize("fence", list(FENCE_COMMANDS))
def test_each_fence_holds_exactly_the_commands_it_is_expected_to(fence: str) -> None:
    """A fence holds its commands in the documented order, and each is a command item.

    This is an inventory: it reads the fence and its commands incidentally, so it guards their
    number and order without being credited as the case that tests them.
    """
    assert example(fence, incidental=True).item.kind == "fence"
    assert example(fence, incidental=True).item.language == "bash"
    assert commands_of(fence, incidental=True) == FENCE_COMMANDS[fence]
    for ref in FENCE_COMMANDS[fence]:
        assert example(ref, incidental=True).item.kind == "command"


def test_each_development_fence_holds_the_commands_it_is_expected_to() -> None:
    """The contributing list repeats the four checks, and the README block adds the install."""
    r9 = [example(ref).argv[0] for ref in commands_of("R9")]
    c5 = [example(ref).argv[0] for ref in commands_of("C5")]
    assert r9 == ["pip", "ruff", "ruff", "mypy", "pytest"]
    assert c5 == ["ruff", "ruff", "mypy", "pytest"]
    assert [example(ref).argv for ref in commands_of("C5")] == [
        example(ref).argv for ref in commands_of("R9")[1:]
    ]


def test_contributing_inline_settings_are_the_ones_pyproject_holds() -> None:
    """``select = ["ALL"]`` and ``asyncio_mode = "auto"`` are read from pyproject.toml."""
    settings = pyproject()
    select = example("CI.select")
    assert select.text == select.entry.approved
    assert tomllib.loads(select.text) == {"select": settings["tool"]["ruff"]["lint"]["select"]}
    mode = example("CI.asyncio")
    assert mode.text == mode.entry.approved
    assert tomllib.loads(mode.text) == {
        "asyncio_mode": settings["tool"]["pytest"]["ini_options"]["asyncio_mode"]
    }


def _run_pytest_on(head: str, tmp_path: Path, body_line: str) -> subprocess.CompletedProcess[str]:
    """Run the repository's pytest configuration over one temporary test file."""
    tests = tmp_path / "tests"
    tests.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    (tests / "__init__.py").write_text("", encoding="utf-8")
    (tests / "test_documented_async.py").write_text(
        f"import asyncio\n\n\n{head}():\n    {body_line}\n", encoding="utf-8"
    )
    env = hermetic_env(tmp_path / "home")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.mark.integration
def test_the_documented_async_pattern_collects_and_runs_an_awaiting_test(tmp_path: Path) -> None:
    """``async def test_*`` collects and runs one case; a plain ``def`` or other prefix does not."""
    found = example("CI.async")
    assert found.text == found.entry.approved
    body = "assert await asyncio.sleep(0, result=42) == 42"
    ran = _run_pytest_on(found.text.replace("*", "documented"), tmp_path / "async", body)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "1 passed" in ran.stdout, ran.stdout

    plain = _run_pytest_on(
        found.text.replace("async def", "def").replace("*", "plain"), tmp_path / "plain", body
    )
    assert plain.returncode != 0, plain.stdout
    assert "SyntaxError" in plain.stdout + plain.stderr

    other = _run_pytest_on(
        found.text.replace("test_", "check_").replace("*", "other"), tmp_path / "other", body
    )
    assert "1 passed" not in other.stdout, other.stdout
    assert "no tests ran" in other.stdout


def test_the_commit_style_example_pair_is_labelled() -> None:
    """The imperative example is the style example and the past-tense one the counter-example."""
    assert example("CI.style.good").text == "Add read-only gating"
    assert example("CI.style.bad").text == "Added read-only gating"
    assert example("CI.style.good").entry.reason == "style-example"
    assert example("CI.style.bad").entry.reason == "counter-example"


# ----- the contributor setup (what can be checked without creating an environment) ---------------


def test_the_clone_and_cd_commands_are_the_repository_and_its_directory() -> None:
    """The clone URL is the project's repository URL and ``cd`` enters the directory it creates."""
    clone = example("C1.clone").argv
    cd = example("C1.cd").argv
    assert clone[:2] == ["git", "clone"]
    assert len(clone) == 3, "the clone command names one URL and no destination"
    repository = pyproject()["project"]["urls"]["Repository"]
    assert clone[2].removesuffix(".git") == repository
    assert cd[0] == "cd"
    assert len(cd) == 2
    assert cd[1] == clone[2].removesuffix(".git").rsplit("/", 1)[1]
    assert example("C1.venv").argv == ["python", "-m", "venv", ".venv"]
    assert example("C1.source").argv == ["source", ".venv/bin/activate"]
    assert example("C1.pip").argv == ["pip", "install", "-e", ".[dev]"]


def test_the_platform_annotations_are_paired_with_their_activation_lines() -> None:
    """The Linux line is annotated Linux/macOS and the PowerShell line Windows, not swapped."""
    source = example("C1.source")
    powershell = example("C1.ps1")
    assert source.annotation == source.entry.approved["annotation"] == "Linux/macOS"
    assert powershell.annotation == powershell.entry.approved["annotation"] == "Windows"
    assert powershell.item.command is not None
    assert powershell.item.command.is_powershell
    assert powershell.raw == powershell.entry.approved["raw"]
    assert source.argv == ["source", ".venv/bin/activate"]


def test_every_registered_command_of_the_documents_has_an_approved_argv_or_raw_form() -> None:
    """A command the registry marks TESTED carries an approved argv (or the PowerShell raw text)."""
    registry = repo_registry()
    discovered = {item.key for d in repo_discoveries().values() for item in d.of_kind("command")}
    for entry in registry.entries:
        if entry.key in discovered and entry.disposition == "TESTED":
            assert entry.argv is not None or (entry.approved or {}).get("raw"), entry.ref


def test_the_mcp_name_comment_is_the_name_in_server_json() -> None:
    """The comment on the first line of the README names the server ``server.json`` names."""
    found = example("R0.mcp_name")
    assert found.text == found.entry.approved
    named = re.fullmatch(r"<!-- mcp-name: (?P<name>\S+) -->\n", found.text)
    assert named is not None, found.text
    manifest = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert named["name"] == manifest["name"]
