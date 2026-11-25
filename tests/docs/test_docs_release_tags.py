"""The release-tag helpers of the compatibility rows, run on tags that are good and not."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.docs import recording, test_docs_release
from tests.docs.harness import hermetic_env, resolve_system_tool
from tests.docs.registry import repo_registry
from tests.docs.release_tags import (
    list_tags,
    release_tags,
    release_tags_of_minor,
    tags_without_row,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


@pytest.mark.parametrize(
    ("tags", "minor", "expected"),
    [
        (["v0.8.0rc1", "v0.8.0", "v0.8.1"], 8, ["v0.8.0", "v0.8.1"]),
        (["v0.8.0", "v0.80.0", "v0.8.0-rc1", "v0.8", "0.8.0", "v1.8.0"], 8, ["v0.8.0"]),
        (["v0.5.0", "v0.5.1", "v0.6.0"], 5, ["v0.5.0", "v0.5.1"]),
        (["v0.8.0rc1"], 8, []),
    ],
    ids=["pre-release", "other-shapes", "historical", "only-pre-release"],
)
def test_only_release_tags_of_the_minor_are_read_for_a_row(
    tags: list[str], minor: int, expected: list[str]
) -> None:
    """A pre-release, another minor and a tag of another shape are not a release of the row."""
    assert release_tags_of_minor(tags, minor) == expected


def test_a_release_tag_whose_minor_has_no_row_is_found() -> None:
    """A tag of a minor or a major the table lacks is reported; pre-releases are not tags of one."""
    tags = ["v0.5.0", "v0.6.1", "v0.8.0rc1", "v0.9.0", "v1.0.0", "nightly"]
    assert release_tags(tags) == ["v0.5.0", "v0.6.1", "v0.9.0", "v1.0.0"]
    assert tags_without_row(tags, {5, 6, 7, 8}) == ["v0.9.0", "v1.0.0"]
    assert tags_without_row(tags, {5, 6, 9}) == ["v1.0.0"]
    assert tags_without_row(["v0.8.0rc1"], {5}) == []


def _run_git(arguments: Sequence[str], env: Mapping[str, str]) -> None:
    """Run the system ``git`` with ``arguments`` and ``env``, and require it to succeed."""
    subprocess.run(  # noqa: S603
        [resolve_system_tool("git"), *arguments],
        env=dict(env),
        check=True,
        timeout=60,
    )


class _Git:
    """The Git of one case: none of the machine's Git configuration reaches its commands.

    Every ``GIT_*`` variable of the inherited environment is dropped, the system file is turned
    off (``GIT_CONFIG_NOSYSTEM``), the global file is the null device, ``HOME`` and
    ``XDG_CONFIG_HOME`` are directories of the case, and a repository is initialised from an empty
    template directory of the case. A ``tag.sort`` the host sets, a signing requirement or a
    configuration in its template cannot then change what the case measures. ``runner`` runs each
    command; a case that checks what is built passes one that records it instead.
    """

    def __init__(
        self,
        tree: Path,
        inherited: Mapping[str, str] | None = None,
        *,
        runner: Callable[[Sequence[str], Mapping[str, str]], None] = _run_git,
    ) -> None:
        home = tree / "home"
        env = hermetic_env(home, inherited)
        self.template = tree / "git-template"
        self.template.mkdir(parents=True)
        xdg = tree / "git-xdg"
        xdg.mkdir()
        env = {key: value for key, value in env.items() if not key.startswith("GIT_")}
        env.update(
            {
                "HOME": str(home),
                "XDG_CONFIG_HOME": str(xdg),
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
            }
        )
        self.env = env
        self._runner = runner

    def run(self, *arguments: str | Path) -> None:
        """Run ``git`` with the case environment and require it to succeed."""
        self._runner([*map(str, arguments)], self.env)

    def repository(self, path: Path, tag: str | None = None) -> None:
        """Create a repository at ``path`` with one empty commit, tagged when ``tag`` is given."""
        self.run("init", "-q", f"--template={self.template}", path)
        if tag is not None:
            self.run(
                "-C",
                path,
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "x",
            )
            self.run("-C", path, "tag", tag)


def test_the_git_of_a_case_keeps_the_machine_configuration_out_of_its_commands(
    case_tree: Path,
) -> None:
    """What the Git of a case hands to ``git``, checked by a runner of the case instead of run.

    The inherited environment brings configuration through ``GIT_*`` variables and a ``HOME`` and
    an ``XDG_CONFIG_HOME`` outside the case. Each command is checked when the runner receives it:
    no inherited ``GIT_*`` variable reaches it, the system file is switched off, the global file is
    the null device, and ``HOME`` and ``XDG_CONFIG_HOME`` resolve inside the case tree. ``init`` is
    exactly ``init -q --template=DIR DESTINATION``, and ``DIR`` is then an empty directory that
    resolves inside the case tree. No Git runs, so the outcome does not depend on the host's Git.
    """
    machine = case_tree.parent / "machine"  # a place outside the case, never created
    inherited = {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "tag.sort",
        "GIT_CONFIG_VALUE_0": "no-such-atom",
        "GIT_CONFIG_SYSTEM": str(machine / "gitconfig"),
        "GIT_CONFIG_GLOBAL": str(machine / "gitconfig"),
        "GIT_TEMPLATE_DIR": str(machine / "template"),
        "GIT_DIR": str(machine / "repository"),
        "HOME": str(machine / "home"),
        "XDG_CONFIG_HOME": str(machine / "xdg"),
    }
    tree = case_tree.resolve()
    destination = case_tree / "repository"
    commands: list[list[str]] = []

    def record(arguments: Sequence[str], env: Mapping[str, str]) -> None:
        variables = {key for key in env if key.startswith("GIT_")}
        assert variables == {"GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL"}, arguments
        assert (env["GIT_CONFIG_NOSYSTEM"], env["GIT_CONFIG_GLOBAL"]) == ("1", os.devnull)
        for name in ("HOME", "XDG_CONFIG_HOME"):
            assert Path(env[name]).resolve().is_relative_to(tree), f"{name}={env[name]}"
        if arguments[0] == "init":
            value = arguments[2].removeprefix("--template=")
            assert list(arguments) == ["init", "-q", f"--template={value}", str(destination)]
            template = Path(value)
            assert template.resolve().is_relative_to(tree), value
            assert template.is_dir(), f"the template {value} is no directory when init runs"
            assert not any(template.iterdir()), f"the template {value} is not empty"
        commands.append(list(arguments))

    _Git(case_tree, inherited, runner=record).repository(destination, "v0.1.0")
    assert [arguments[0] for arguments in commands] == ["init", "-C", "-C"], commands


def test_a_failed_tag_query_fails_and_is_not_an_empty_list(case_tree: Path) -> None:
    """A directory that is no repository fails the query, wherever the case tree is.

    ``git`` looks for a repository in the directories above the one it starts in, so a checkout
    that holds the temporary directory would answer. The case builds such a repository itself and
    shows that the query succeeds from the directory inside it, then fences the search with
    ``GIT_CEILING_DIRECTORIES`` and requires the failure.
    """
    git = _Git(case_tree)
    enclosing = case_tree / "enclosing"
    git.repository(enclosing, "v0.1.0")
    plain = enclosing / "plain"
    plain.mkdir()
    assert list_tags(plain, git.env, case_tree) == ["v0.1.0"], "no enclosing repository"
    fenced = {**git.env, "GIT_CEILING_DIRECTORIES": str(enclosing.resolve())}
    with pytest.raises(AssertionError, match="exited"):
        list_tags(plain, fenced, case_tree)


def test_a_successful_query_of_a_repository_without_tags_is_an_empty_list(case_tree: Path) -> None:
    """Only a query that succeeded may report no tags (the last row may have none then)."""
    repository = case_tree / "repository"
    git = _Git(case_tree)
    git.repository(repository)
    assert list_tags(repository, git.env, case_tree) == []
    git.repository(repository, "v0.1.0")
    assert list_tags(repository, git.env, case_tree) == ["v0.1.0"]


TAG_ROW_CASE = "tests/docs/test_docs_release.py::test_every_release_tag_has_a_row_of_its_minor"


def test_the_release_tag_case_reads_exactly_the_table_cells_the_registry_names_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each version and range cell the case compares with a tag is a read the registry credits.

    The report checker compares the references a case read with the registry's claim for it, so a
    case that reads a cell the registry does not name fails the release-docs job. The case runs
    here, on tags of the published shape, under the id it has in that job, and what the recorder
    noted is compared with the claim.
    """
    monkeypatch.setenv("PYTEST_CURRENT_TEST", f"{TAG_ROW_CASE} (call)")
    recording.ACCESSES.pop(TAG_ROW_CASE, None)
    try:
        test_docs_release.test_every_release_tag_has_a_row_of_its_minor(
            ("v0.5.0", "v0.5.1", "v0.6.0", "v0.7.0", "v0.8.0rc1")
        )
        read = recording.ACCESSES.get(TAG_ROW_CASE, set())
    finally:
        recording.ACCESSES.pop(TAG_ROW_CASE, None)
    assert read, "the case read no table cell, so there is nothing to compare"
    named = {
        f"{e.ref}={e.key}" for e in repo_registry().entries if e.ref and TAG_ROW_CASE in e.tests
    }
    assert read == named
