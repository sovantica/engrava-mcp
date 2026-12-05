"""Bindings that need the release tags and Node: the compatibility rows, the commit subjects and
the release command.

These cases carry the ``docs_release`` marker, so the default selection deselects them and the
release-notes job runs them with the tags fetched and Node installed. A tag, a Node tool or a
package that is missing is a failure, never a skip: a check that quietly stops running is the
defect these tests exist to catch.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from tests.docs.harness import (
    hermetic_env,
    node_environment,
    resolve_node_tool,
    resolve_system_tool,
    with_test_python,
)
from tests.docs.registry import REPO_ROOT, example, repo_registry
from tests.docs.release_tags import (
    GIT_TIMEOUT_SECONDS,
    RELEASE_TAG,
    list_tags,
    release_tags,
    release_tags_of_minor,
    tags_without_row,
)
from tests.docs.support import compatibility_rows

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

pytestmark = pytest.mark.docs_release

#: The release tags published at this head. The clone must carry every one of them, so a partial
#: fetch cannot leave a historical row without the tag that proves it.
PUBLISHED_TAGS = ("v0.5.0", "v0.5.1", "v0.6.0", "v0.7.0")

#: The row of the compatibility table that targets the checkout's own minor; every row above it is
#: historical and needs at least one release tag of its minor.
LAST_ROW = "I0.r4"

#: Names of the variables that point at the Node packages the job installed.
COMMITLINT_DIR_VARIABLE = "ENGRAVA_DOCS_COMMITLINT_DIR"
NOTES_NODE_DIR_VARIABLE = "ENGRAVA_MCP_NOTES_NODE_DIR"

#: A Conventional Commits header: ``type[(scope)][!]: subject``.
HEADER = re.compile(r"^[a-z]+(\([^)]+\))?!?: \S.*$")

#: The date the release-command case substitutes for the documented placeholder.
RELEASE_DATE = "2030-01-02"


def newest_release_tag(tags: Sequence[str]) -> str:
    """Return the greatest release tag (``vX.Y.Z``) by version, ignoring any other tag."""
    releases = [
        (tuple(int(part) for part in found.groups()), tag)
        for tag in tags
        if (found := RELEASE_TAG.fullmatch(tag))
    ]
    assert releases, f"no release tag among {list(tags)}"
    return max(releases)[1]


def successor_version(tags: Sequence[str], changelog: str = "") -> str:
    """Return a version newer than every release tag and not yet a section of the changelog.

    Release preparation writes the changelog section before the tag exists, so the next patch of
    the greatest tag can already be a section; the generator refuses to write it twice. The patch
    number is raised until the version has no section.
    """
    major, minor, patch = (
        int(part) for part in newest_release_tag(tags).removeprefix("v").split(".")
    )
    patch += 1
    while re.search(rf"^## \[{major}\.{minor}\.{patch}\]", changelog, re.MULTILINE):
        patch += 1
    return f"{major}.{minor}.{patch}"


def _git(*args: str, cwd: Path, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    """Run ``git`` with the case environment."""
    return subprocess.run(  # noqa: S603
        [resolve_system_tool("git"), *args],
        cwd=cwd,
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
        timeout=GIT_TIMEOUT_SECONDS,
    )


def _engrava_requirement(pyproject_text: str) -> SpecifierSet:
    """Read the plain ``engrava`` requirement of a ``pyproject.toml`` text."""
    dependencies = tomllib.loads(pyproject_text)["project"]["dependencies"]
    plain = [
        requirement
        for requirement in map(Requirement, dependencies)
        if canonicalize_name(requirement.name) == "engrava" and not requirement.extras
    ]
    assert len(plain) == 1, f"expected one plain engrava requirement, found {plain}"
    return plain[0].specifier


def _minor_of_floor(specifier: SpecifierSet) -> int:
    """The minor version of the ``>=`` floor of a specifier set."""
    floors = [spec.version for spec in specifier if spec.operator == ">="]
    assert len(floors) == 1, f"expected one >= floor in {specifier}"
    parts = floors[0].split(".")
    assert parts[0] == "0", f"{floors[0]}: this row layout is for 0.x versions"
    return int(parts[1])


#: Per row of the compatibility table: the cell of its version and the cell of its range.
ROW_CELLS = {
    "I0.r1": ("I0.r1.version", "I0.r1.range"),
    "I0.r2": ("I0.r2.version", "I0.r2.range"),
    "I0.r3": ("I0.r3.version", "I0.r3.range"),
    "I0.r4": ("I0.r4.version", "I0.r4.range"),
}


def test_every_row_of_the_compatibility_table_has_its_case() -> None:
    """The cases below are for the rows the table has now: none more, none fewer."""
    assert [(v.entry.ref, r.entry.ref) for v, r in compatibility_rows()] == list(ROW_CELLS.values())


@pytest.fixture(scope="session")
def checkout_tags(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, ...]:
    """Every tag of the checkout, listed once by a checked and bounded command.

    The four published tags must all be present, so a partial fetch fails every case that reads
    the tags, with the instruction to fetch them.
    """
    work = tmp_path_factory.mktemp("tags")
    tags = list_tags(REPO_ROOT, hermetic_env(work / "home"), work)
    absent = [tag for tag in PUBLISHED_TAGS if tag not in tags]
    assert not absent, f"the tags {absent} are missing (fetch the tags)"
    return tuple(tags)


def test_every_release_tag_has_a_row_of_its_minor(checkout_tags: tuple[str, ...]) -> None:
    """A release tag of a minor the compatibility table has no row for is not silently skipped."""
    minors = set()
    for version, _range in compatibility_rows():
        cell = re.fullmatch(r"0\.(\d+)\.x", version.text)
        assert cell is not None, f"{version.text!r} is not 0.N.x"
        minors.add(int(cell[1]))
    missing = tags_without_row(checkout_tags, minors)
    assert not missing, f"release tags without a row in the table: {missing}"


def _declared_at_tag(
    tag: str, repository: Path, work: Path, env: Mapping[str, str]
) -> tuple[str, SpecifierSet]:
    """Read the version and the ``engrava`` requirement ``pyproject.toml`` declared at a tag."""
    shown = _git("-C", str(repository), "show", f"{tag}:pyproject.toml", cwd=work, env=env)
    assert shown.returncode == 0, f"the tag {tag} cannot be read (fetch the tags): {shown.stderr}"
    return tomllib.loads(shown.stdout)["project"]["version"], _engrava_requirement(shown.stdout)


@pytest.mark.parametrize("row", list(ROW_CELLS))
def test_each_compatibility_row_matches_the_requirement_of_its_first_tag(
    row: str, tmp_path: Path, checkout_tags: tuple[str, ...]
) -> None:
    """Both cells of a row are the minor and range ``pyproject.toml`` declared at its release tags.

    The case id keeps its first-tag name; the case reads every release tag of the row's minor.
    A historical row needs at least one release tag of its minor, and every tag it has is read.
    The last row also keeps its comparison with the checkout, and checks the release tags it has,
    possibly none before the minor's first release. A pre-release tag is neither counted nor read.
    """
    headers = [example("I0.h1"), example("I0.h2")]
    assert [found.text for found in headers] == ["engrava-mcp", "Works with engrava"]
    assert [found.entry.approved for found in headers] == [found.text for found in headers]
    version_ref, range_ref = ROW_CELLS[row]
    version = example(version_ref)
    range_cell = example(range_ref)
    assert version.text == version.entry.approved
    assert range_cell.text == range_cell.entry.approved
    cell = re.fullmatch(r"0\.(\d+)\.x", version.text)
    assert cell is not None, f"{version.text!r} is not 0.N.x"
    minor = int(cell[1])
    assert range_cell.text == f">=0.{minor},<0.{minor + 1}", (
        f"{row}: {range_cell.text!r} for 0.{minor}.x"
    )

    env = hermetic_env(tmp_path / "home")
    tags = release_tags_of_minor(release_tags(checkout_tags), minor)
    if row != LAST_ROW:
        assert tags, f"{row}: no release tag of 0.{minor}.x (fetch the tags)"
    for tag in tags:
        tag_version, declared = _declared_at_tag(tag, REPO_ROOT, tmp_path, env)
        assert tag_version.startswith(f"0.{minor}."), (
            f"{tag} carries {tag_version}, not 0.{minor}.x"
        )
        assert SpecifierSet(range_cell.text) == declared, (
            f"{row}: the table says {range_cell.text!r} but {declared} was declared at {tag}"
        )
    if row == LAST_ROW:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        declared = _engrava_requirement(pyproject)
        assert _minor_of_floor(declared) == minor, (
            f"the checkout declares {declared}, not 0.{minor}"
        )
        assert SpecifierSet(range_cell.text) == declared, (
            f"{row}: the table says {range_cell.text!r} but {declared} was declared"
        )


def _commitlint_directory() -> Path:
    """The directory holding the commitlint packages the job installed."""
    value = os.environ.get(COMMITLINT_DIR_VARIABLE)
    assert value, f"{COMMITLINT_DIR_VARIABLE} is unset: install commitlint as commitlint.yml does"
    directory = Path(value)
    assert (directory / "node_modules").is_dir(), f"{directory} holds no node_modules"
    return directory


def _commitlint_pins() -> dict[str, str]:
    """Read the commitlint package majors that ``commitlint.yml`` installs."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "commitlint.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["commitlint"]["steps"]
    install = next(step["run"] for step in steps if step.get("name") == "Install commitlint")
    pins = {}
    for word in shlex.split(install.replace("\\\n", " ")):
        found = re.fullmatch(r"(@commitlint/[a-z-]+)@(\d+)", word)
        if found:
            pins[found[1]] = found[2]
    assert set(pins) == {"@commitlint/cli", "@commitlint/config-conventional"}, pins
    return pins


def _lint(message: str, case_tree: Path) -> subprocess.CompletedProcess[str]:
    """Run ``npx commitlint`` over a message with a configuration that extends the repository's.

    The configuration composes ``.commitlintrc.js`` and sets ``defaultIgnores: false`` and
    ``ignores: []``, so no subject takes an ignore path: ``Merge ...``, ``Revert ...`` and a bare
    version subject are linted like any other.
    """
    directory = _commitlint_directory()
    installed = {}
    for package, major in _commitlint_pins().items():
        manifest = json.loads(
            (directory / "node_modules" / package / "package.json").read_text(encoding="utf-8")
        )
        installed[package] = manifest["version"]
        assert manifest["version"].split(".")[0] == major, (
            f"{package} {manifest['version']} is not {major}.x"
        )
    work = case_tree / "lint"
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "node_modules").exists():
        (work / "node_modules").symlink_to(directory / "node_modules", target_is_directory=True)
    (work / "commitlint.config.js").write_text(
        f"const base = require({json.dumps(str(REPO_ROOT / '.commitlintrc.js'))});\n"
        "module.exports = { ...base, defaultIgnores: false, ignores: [] };\n",
        encoding="utf-8",
    )
    return subprocess.run(  # noqa: S603
        [
            resolve_node_tool("npx"),
            "--no-install",
            "commitlint",
            "--config",
            "commitlint.config.js",
        ],
        cwd=work,
        env=node_environment(case_tree / "home"),
        input=message,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.mark.parametrize(
    "ref", ["B.subject.1", "B.subject.2", "B.subject.3", "B.subject.4", "B.subject.release"]
)
def test_each_example_commit_subject_passes_the_repositorys_commitlint_rules(
    ref: str, case_tree: Path
) -> None:
    """A documented subject has the Conventional Commits form and passes this repository's rules."""
    found = example(ref)
    assert found.text == found.entry.approved
    subject = found.text.replace("X.Y.Z", "0.8.0")
    assert HEADER.match(subject), f"{subject!r} is not 'type[(scope)][!]: subject'"
    result = _lint(subject, case_tree)
    assert result.returncode == 0, (
        f"commitlint refuses {subject!r}:\n{result.stdout}{result.stderr}"
    )


@pytest.mark.parametrize("subject", ["chore(bad-scope): 0.8.0", "Merge nonsense"])
def test_the_commitlint_controls_fail_so_the_check_can_fail(subject: str, case_tree: Path) -> None:
    """A scope outside the list and an ignorable ``Merge`` subject are both refused by the check."""
    result = _lint(subject, case_tree)
    assert result.returncode != 0, f"commitlint accepted {subject!r}:\n{result.stdout}"
    accepted = _lint("chore(release): 0.8.0", case_tree)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


def _setup_command() -> list[str]:
    """Find the documented generator setup command in ``BRANCHING.md``.

    The command is registered under the reference ``B.setup`` when ``BRANCHING.md`` documents
    it, and its approved argument vector is read back from the document like any other command.

    Returns:
        Its argument vector: ``npm install --no-save --no-package-lock`` and the pins of the
        notes script as ``name@version``.

    Raises:
        AssertionError: When ``BRANCHING.md`` documents no such command.

    """
    script = REPO_ROOT / "scripts" / "release_notes.py"
    spec = importlib.util.spec_from_file_location("release_notes_for_docs", script)
    assert spec is not None
    assert spec.loader is not None
    notes = importlib.util.module_from_spec(spec)
    sys.modules["release_notes_for_docs"] = notes
    spec.loader.exec_module(notes)
    pins = [f"{name}@{version}" for name, version in notes.NODE_PINS.items()]
    expected = ["npm", "install", "--no-save", "--no-package-lock", *pins]
    if "B.setup" not in repo_registry().by_ref():
        message = (
            "BRANCHING.md documents no command that installs the pinned notes generator: "
            f"expected {' '.join(expected)!r} (without it the release command fails with "
            "ERR_MODULE_NOT_FOUND)"
        )
        raise AssertionError(message)
    assert example("B.setup").argv == expected
    return expected


def test_the_release_command_adds_its_section_to_the_changelog(case_tree: Path) -> None:
    """In a clone with the tags, the documented setup then the documented release command work."""
    setup = _setup_command()
    release = example("B.release")
    assert release.argv[:3] == ["python", "scripts/release_notes.py", "--changelog"]

    env = node_environment(
        case_tree / "home",
        {
            "GIT_AUTHOR_NAME": "docs",
            "GIT_AUTHOR_EMAIL": "docs@example.invalid",
            "GIT_COMMITTER_NAME": "docs",
            "GIT_COMMITTER_EMAIL": "docs@example.invalid",
        },
    )
    clone = case_tree / "clone"
    cloned = _git("clone", "--quiet", str(REPO_ROOT), str(clone), cwd=case_tree, env=env)
    assert cloned.returncode == 0, cloned.stderr
    tags = _git("tag", "--list", "v*", cwd=clone, env=env).stdout.split()
    assert {"v0.5.0", "v0.6.0", "v0.7.0"} <= set(tags), f"the clone has no tags: {tags}"
    newest = newest_release_tag(tags)
    version = successor_version(tags, (clone / "CHANGELOG.md").read_text(encoding="utf-8"))
    substituted = [
        {"X.Y.Z": version, "YYYY-MM-DD": RELEASE_DATE}.get(word, word) for word in release.argv
    ]

    installed = subprocess.run(  # noqa: S603
        [resolve_node_tool(setup[0]), *setup[1:]],
        cwd=clone,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr

    entry = "add a documented release command entry"
    committed = _git(
        "commit", "--allow-empty", "--quiet", "-m", f"feat: {entry}", cwd=clone, env=env
    )
    assert committed.returncode == 0, committed.stderr
    follows = _git("merge-base", "--is-ancestor", newest, "HEAD", cwd=clone, env=env)
    assert follows.returncode == 0, f"the synthetic commit does not follow {newest}"
    since = _git("rev-list", f"{newest}..HEAD", "--grep", entry, cwd=clone, env=env)
    assert len(since.stdout.split()) == 1, f"the commit is not the one after {newest}"

    before = (clone / "CHANGELOG.md").read_text(encoding="utf-8")
    ran = subprocess.run(  # noqa: S603
        with_test_python(substituted),
        cwd=clone,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    after = (clone / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(
        rf"^## \[{re.escape(version)}\]\([^)]*\) \({RELEASE_DATE}\)$", after, re.MULTILINE
    )
    assert heading is not None, f"no section headed {version} dated {RELEASE_DATE}:\n{after[:400]}"
    section = after[heading.start() :].split("\n## [", 1)[0]
    assert entry in section, f"the section lacks the commit's entry:\n{section}"
    assert after.endswith(before[before.index("\n## [") :]), (
        "the older sections must stay as they were"
    )


@pytest.mark.parametrize(
    ("tags", "newest", "successor"),
    [
        (["v0.5.0", "v0.5.1", "v0.6.0", "v0.7.0"], "v0.7.0", "0.7.1"),
        (["v0.7.0", "v1.0.0", "v0.9.5"], "v1.0.0", "1.0.1"),
        (["v0.9.0", "v0.10.0", "v0.10.0-rc1", "nightly"], "v0.10.0", "0.10.1"),
    ],
)
def test_the_fixture_version_is_newer_than_every_release_tag(
    tags: list[str], newest: str, successor: str
) -> None:
    """The version the release case substitutes follows the greatest release tag, numerically."""
    assert newest_release_tag(tags) == newest
    assert successor_version(tags) == successor
    assert all(
        Version(successor) > Version(tag.removeprefix("v"))
        for tag in tags
        if RELEASE_TAG.fullmatch(tag)
    )


def test_the_fixture_version_skips_a_section_the_changelog_already_has() -> None:
    """With v0.7.0 as the newest tag and a 0.7.1 section present, the version is 0.7.2."""
    tags = ["v0.6.0", "v0.7.0"]
    changelog = "# Changelog\n\n## [0.7.2](url) (2026-01-02)\n\n## [0.7.1](url) (2026-01-01)\n"
    assert successor_version(tags) == "0.7.1"
    assert successor_version(tags, "## [0.7.1](url) (2026-01-01)\n") == "0.7.2"
    assert successor_version(tags, changelog) == "0.7.3"
    assert successor_version(tags, "## [0.7.10](url)\n") == "0.7.1"
