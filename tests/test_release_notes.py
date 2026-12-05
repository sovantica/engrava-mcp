"""Tests for ``scripts/release_notes.py``: the GitHub Release body and the CHANGELOG section.

Most tests run the script's own logic against throwaway git repositories, with the notes
generator, PyPI and the gh CLI replaced by fakes, so every refusal can be seen on its own.
The tests marked ``integration`` run the real Node generator. They need the two pinned npm
packages: install them with the command the script prints, in a directory of your choice,
and point ``ENGRAVA_MCP_NOTES_NODE_DIR`` at it (the repository root also works).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "release_notes.py"
DATA = Path(__file__).resolve().parent / "data" / "release_notes"
FIXTURE_URL = "https://example.test/acme/widget"
UPLOAD_DAY = "2026-11-20"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["release_notes"] = module
    spec.loader.exec_module(module)
    return module


rn = _load_script()


def _find_node_dir() -> Path | None:
    candidates = [os.environ.get("ENGRAVA_MCP_NOTES_NODE_DIR"), str(REPO_ROOT)]
    for candidate in candidates:
        if candidate and (Path(candidate) / "node_modules" / "@semantic-release").is_dir():
            return Path(candidate)
    return None


NODE_DIR = _find_node_dir()
needs_node = pytest.mark.skipif(
    NODE_DIR is None or shutil.which("node") is None,
    reason="the pinned notes generator is not installed (see ENGRAVA_MCP_NOTES_NODE_DIR)",
)
needs_node_binary = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
# Python added os.set_blocking for pipes on Windows in 3.12; the reader test needs it to make
# the pipe non-blocking, so on Windows with 3.11 it is skipped rather than failing in its setup.
needs_pipe_blocking_mode = pytest.mark.skipif(
    not hasattr(os, "set_blocking"),
    reason="os.set_blocking is not available here (pipes on Windows need Python 3.12)",
)
real_generator = pytest.mark.integration


# ---------------------------------------------------------------------------
# a throwaway git repository
# ---------------------------------------------------------------------------

GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.test",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.test",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}

CHANGELOG_HEAD = (
    "# Changelog\n\nAll notable changes are documented here.\n\n"
    "Sections from 0.8.0 on are generated.\n\n"
)
CHANGELOG_LEGACY = "## [0.7.0]\n\n### Added\n\n- A hand-written entry.\n\n- Another one.\n"


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return stdout."""
    result = subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
        env=GIT_ENV,
    )
    return result.stdout


def commit(repo: Path, message: str, files: dict[str, str] | None = None) -> str:
    """Commit ``files`` (or nothing) with ``message``; return the full hash."""
    for name, content in (files or {}).items():
        (repo / name).write_bytes(content.encode())
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD").strip()


def new_repo(root: Path) -> Path:
    """An empty repository on ``main``."""
    repo = root / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    return repo


def section_text(version: str, entry: str = "add a thing") -> str:
    """A CHANGELOG section in the generator's format, with one Added entry."""
    return (
        f"## [{version}]({FIXTURE_URL}/compare/v0.7.0...v{version}) ({UPLOAD_DAY})\n\n"
        f"### Added\n\n* **tools:** {entry} ([1234567]({FIXTURE_URL}/commit/1234567))\n"
    )


def make_release_repo(
    root: Path,
    versions: Sequence[str] = ("0.8.0",),
    section_for: Callable[[str], str | None] = section_text,
) -> Path:
    """A repository with the tag v0.7.0 and, for each version, a feat commit and a tag."""
    repo = new_repo(root)
    commit(repo, "chore: start", {"CHANGELOG.md": CHANGELOG_HEAD + CHANGELOG_LEGACY})
    git(repo, "tag", "v0.7.0")
    for version in versions:
        commit(repo, f"feat(tools): add a thing in {version}")
        text = CHANGELOG_HEAD + CHANGELOG_LEGACY
        section = section_for(version)
        if section is not None:
            text = text.replace("## [0.7.0]", section + "\n## [0.7.0]")
        commit(repo, f"chore(release): {version}", {"CHANGELOG.md": text})
        git(repo, "tag", f"v{version}")
    return repo


# ---------------------------------------------------------------------------
# the outside world, faked
# ---------------------------------------------------------------------------


class FakeGh:
    """Records every gh call and answers ``release view`` / ``release create``."""

    def __init__(
        self,
        *,
        exists: bool = False,
        view_error: str | None = None,
        create_error: str | None = None,
    ) -> None:
        self.exists = exists
        self.view_error = view_error
        self.create_error = create_error
        self.calls: list[list[str]] = []
        self.body: str | None = None

    def __call__(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(args))
        if list(args[:2]) == ["release", "view"]:
            if self.view_error:
                return subprocess.CompletedProcess(args, 1, "", self.view_error)
            if self.exists:
                return subprocess.CompletedProcess(args, 0, '{"tagName": "x"}', "")
            return subprocess.CompletedProcess(args, 1, "", "release not found")
        if list(args[:2]) == ["release", "create"]:
            self.body = Path(args[args.index("--notes-file") + 1]).read_text(encoding="utf-8")
            if self.create_error:
                return subprocess.CompletedProcess(args, 1, "", self.create_error)
            return subprocess.CompletedProcess(args, 0, "", "")
        msg = f"unexpected gh call {args}"
        raise AssertionError(msg)

    @property
    def creates(self) -> list[list[str]]:
        """The ``release create`` calls."""
        return [call for call in self.calls if call[:2] == ["release", "create"]]


def pypi_serving(*versions: str) -> Callable[[str], dict[str, Any] | None]:
    """A PyPI fake that serves exactly ``versions``."""

    def fetch(version: str) -> dict[str, Any] | None:
        if version not in versions:
            return None
        return {"urls": [{"upload_time_iso_8601": f"{UPLOAD_DAY}T09:30:00.000000Z"}]}

    return fetch


def same_entries_generator(entry: str = "add a thing") -> Callable[[rn.NotesRequest], str]:
    """A generator whose notes list the same entry as ``section_text``, with another date."""

    def generate(request: rn.NotesRequest) -> str:
        return section_text(request.version, entry).replace(UPLOAD_DAY, "2000-01-01")

    return generate


def backends(
    gh: FakeGh,
    *,
    served: Sequence[str] = ("0.8.0", "0.9.0"),
    generate: Callable[[rn.NotesRequest], str] | None = None,
) -> rn.Backends:
    """Backends with a fake generator, PyPI and gh."""
    return rn.Backends(
        generate=generate or same_entries_generator(),
        pypi_release=pypi_serving(*served),
        gh=gh,
    )


def run_main(
    repo: Path, argv: Sequence[str], fake: rn.Backends, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    """Run ``main`` against ``repo``; return (exit code, stdout, stderr)."""
    code = rn.main(["--repo-dir", str(repo), "--main-ref", "main", *argv], fake)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# the type mapping
# ---------------------------------------------------------------------------

#: engrava's presetConfig.types, written out again here so that changing one entry of the
#: script's copy fails this test. It is the same list as in engrava's .releaserc.json.
EXPECTED_TYPES = [
    {"type": "feat", "section": "Added"},
    {"type": "fix", "section": "Fixed"},
    {"type": "perf", "section": "Changed"},
    {"type": "docs", "section": "Documentation", "hidden": True},
    {"type": "refactor", "section": "Changed", "hidden": True},
    {"type": "test", "section": "Tests", "hidden": True},
    {"type": "build", "section": "Build", "hidden": True},
    {"type": "ci", "section": "CI", "hidden": True},
    {"type": "chore", "section": "Chore", "hidden": True},
]


def test_preset_types_equal_the_pinned_mapping() -> None:
    assert list(rn.PRESET_TYPES) == EXPECTED_TYPES


def test_preset_types_header_names_the_source_file() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    header = source[: source.index("PRESET_TYPES: tuple")]
    assert ".releaserc.json" in header
    assert "presetConfig.types" in header
    assert "release-notes-generator" in header


def test_preset_types_equal_engrava_releaserc_when_it_is_at_hand() -> None:
    candidates = [
        os.environ.get("ENGRAVA_RELEASERC"),
        str(REPO_ROOT.parent / "engrava" / ".releaserc.json"),
    ]
    path = next((Path(c) for c in candidates if c and Path(c).is_file()), None)
    if path is None:
        pytest.skip("engrava's .releaserc.json is not at hand (set ENGRAVA_RELEASERC)")
    config = json.loads(path.read_text(encoding="utf-8"))
    generator = next(
        plugin[1]
        for plugin in config["plugins"]
        if isinstance(plugin, list) and plugin[0] == "@semantic-release/release-notes-generator"
    )
    assert generator["preset"] == "conventionalcommits"
    assert generator["presetConfig"]["types"] == list(rn.PRESET_TYPES)


def test_node_pins_equal_the_workflow_install_line() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "github-release.yml").read_text(
        encoding="utf-8"
    )
    for name, pin in rn.NODE_PINS.items():
        assert f"{name}@{pin}" in workflow


# ---------------------------------------------------------------------------
# versions and tags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("v0.8.0", (0, 8, 0)),
        ("v10.20.30", (10, 20, 30)),
        ("0.8.0", None),
        ("v0.8", None),
        ("v0.8.0rc1", None),
        ("vx.y.z", None),
    ],
)
def test_parse_tag(tag: str, expected: tuple[int, int, int] | None) -> None:
    assert rn.parse_tag(tag) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.8.0", (0, 8, 0)), ("1.0", None), ("v0.8.0", None), ("0.8.0.1", None)],
)
def test_parse_version(version: str, expected: tuple[int, int, int] | None) -> None:
    assert rn.parse_version(version) == expected


def test_previous_tag_is_the_highest_below_by_version_not_by_date(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    commit(repo, "chore: start")
    # created in an order that is neither version order nor lexical order
    for tag in ("v0.9.0", "v0.10.0", "v0.2.0", "v0.10.1", "not-a-version"):
        commit(repo, f"chore: {tag}")
        git(repo, "tag", tag)
    assert rn.previous_tag(repo, (0, 10, 1)) == "v0.10.0"
    assert rn.previous_tag(repo, (0, 10, 0)) == "v0.9.0"
    assert rn.previous_tag(repo, (0, 9, 0)) == "v0.2.0"
    assert rn.previous_tag(repo, (0, 2, 0)) is None
    assert [name for _, name in rn.version_tags(repo)] == [
        "v0.2.0",
        "v0.9.0",
        "v0.10.0",
        "v0.10.1",
    ]


# ---------------------------------------------------------------------------
# helpers on notes and the CHANGELOG
# ---------------------------------------------------------------------------


def test_entries_ignore_the_heading_and_its_date() -> None:
    first = section_text("0.8.0")
    second = first.replace(UPLOAD_DAY, "1999-12-31")
    assert rn.entries(first) == rn.entries(second)
    assert len(rn.entries(first)) == 1


def test_entries_keep_a_wrapped_entry_whole_and_see_every_group() -> None:
    notes = (
        "## [1.0.0](u) (2026-01-01)\n\n### Added\n\n* one\n* two\n  continued\n\n"
        "### Fixed\n\n* three\n"
    )
    assert rn.entries(notes) == [
        ("### Added", "* one"),
        ("### Added", "* two\n  continued"),
        ("### Fixed", "* three"),
    ]


def test_entries_differ_when_an_entry_moves_to_another_group() -> None:
    added = "## [1.0.0](u) (2026-01-01)\n\n### Added\n\n* one\n"
    fixed = "## [1.0.0](u) (2026-01-01)\n\n### Fixed\n\n* one\n"
    assert rn.entries(added) != rn.entries(fixed)


def test_changelog_section_cuts_at_the_next_section() -> None:
    text = CHANGELOG_HEAD + section_text("0.8.0") + "\n" + CHANGELOG_LEGACY
    assert rn.changelog_section(text, "0.8.0") == section_text("0.8.0")
    assert rn.changelog_section(text, "0.7.0") == CHANGELOG_LEGACY
    assert rn.changelog_section(text, "0.9.0") is None
    assert rn.changelog_section(text, "0.8") is None


def test_changelog_section_of_the_last_section_runs_to_the_end() -> None:
    assert rn.changelog_section(CHANGELOG_HEAD + CHANGELOG_LEGACY, "0.7.0") == CHANGELOG_LEGACY


def test_insert_section_goes_above_the_newest_section_and_changes_nothing_else() -> None:
    original = CHANGELOG_HEAD + CHANGELOG_LEGACY
    updated = rn.insert_section(original, section_text("0.8.0"))
    assert updated == CHANGELOG_HEAD + section_text("0.8.0") + "\n" + CHANGELOG_LEGACY
    assert updated.replace(section_text("0.8.0") + "\n", "") == original


def test_insert_section_into_a_changelog_with_no_section() -> None:
    updated = rn.insert_section("# Changelog\n", section_text("0.8.0"))
    assert updated == "# Changelog\n\n" + section_text("0.8.0")


def test_with_heading_date_replaces_only_the_date() -> None:
    notes = section_text("0.8.0")
    assert rn.with_heading_date(notes, "2001-02-03") == notes.replace(UPLOAD_DAY, "2001-02-03")


def test_with_heading_date_refuses_notes_without_a_dated_heading() -> None:
    with pytest.raises(rn.NotesError, match="dated heading"):
        rn.with_heading_date("### Added\n\n* one\n", "2001-02-03")


def test_pypi_day_is_the_earliest_upload() -> None:
    release = {
        "urls": [
            {"upload_time_iso_8601": "2026-10-02T12:00:00.000000Z"},
            {"upload_time_iso_8601": "2026-10-01T23:59:59.000000Z"},
        ]
    }
    assert rn.pypi_day(release) == "2026-10-01"
    assert rn.pypi_day({"urls": []}) is None
    assert rn.pypi_day({}) is None


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, *_: object) -> bytes:
        return json.dumps(self.payload).encode()


def test_fetch_pypi_release_reads_the_project_json(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def urlopen(url: str, timeout: int) -> _Response:
        seen.append(url)
        assert timeout > 0
        return _Response({"urls": [1]})

    monkeypatch.setattr(rn.urllib.request, "urlopen", urlopen)
    assert rn.fetch_pypi_release("0.8.0") == {"urls": [1]}
    assert seen == ["https://pypi.org/pypi/engrava-mcp/0.8.0/json"]


@pytest.mark.parametrize(
    ("error", "found"),
    [
        (urllib.error.HTTPError("u", 404, "nf", {}, None), None),  # type: ignore[arg-type]
    ],
)
def test_fetch_pypi_release_returns_none_for_an_unknown_version(
    monkeypatch: pytest.MonkeyPatch, error: Exception, found: None
) -> None:
    def urlopen(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr(rn.urllib.request, "urlopen", urlopen)
    assert rn.fetch_pypi_release("9.9.9") is found


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.HTTPError("u", 500, "boom", {}, None),  # type: ignore[arg-type]
        urllib.error.URLError("no route"),
        TimeoutError("slow"),
    ],
)
def test_fetch_pypi_release_fails_when_pypi_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def urlopen(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr(rn.urllib.request, "urlopen", urlopen)
    with pytest.raises(rn.NotesError, match="could not read"):
        rn.fetch_pypi_release("0.8.0")


def test_run_gh_passes_its_arguments_to_the_gh_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(args: Sequence[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(list(args))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(rn, "_run", fake_run)
    rn.run_gh(["release", "view", "v0.8.0"])
    assert seen == [["gh", "release", "view", "v0.8.0"]]


def test_default_backends_use_the_real_generator_pypi_and_gh() -> None:
    real = rn.default_backends()
    assert real.generate is rn.generate_with_node
    assert real.pypi_release is rn.fetch_pypi_release
    assert real.gh is rn.run_gh
    assert rn.default_backends(lambda _: "x").generate(None) == "x"


# ---------------------------------------------------------------------------
# the Release job: every refusal
# ---------------------------------------------------------------------------


def test_a_matching_section_is_published_verbatim_with_the_app_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    code, out, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert (code, err) == (0, "")
    assert "Created the Release v0.8.0" in out
    assert len(gh.creates) == 1
    create = gh.creates[0]
    assert create[:3] == ["release", "create", "v0.8.0"]
    assert create[3:7] == ["--verify-tag", "--title", "v0.8.0", "--notes-file"]
    assert create[8:] == ["--latest=true"]
    assert gh.body == section_text("0.8.0")  # the section, byte for byte, with its own date


def test_an_unknown_tag_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.8.1"], backends(gh), capsys)
    assert code == 1
    assert "v0.8.1" in err
    assert "does not exist" in err
    assert gh.calls == []


@pytest.mark.parametrize("tag", ["0.8.0", "v0.8", "latest", "v0.8.0rc1"])
def test_a_tag_that_is_not_a_version_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tag: str
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", tag], backends(gh), capsys)
    assert code == 1
    assert "vX.Y.Z" in err
    assert gh.calls == []


def test_a_tag_off_main_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_release_repo(tmp_path)
    git(repo, "checkout", "-q", "-b", "side", "v0.7.0")
    commit(repo, "feat(tools): a side change")
    git(repo, "tag", "v0.9.0")
    git(repo, "checkout", "-q", "main")
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.9.0"], backends(gh), capsys)
    assert code == 1
    assert "v0.9.0" in err
    assert "not reachable from main" in err
    assert gh.creates == []


def test_a_version_pypi_does_not_serve_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh, served=("0.7.0",)), capsys)
    assert code == 1
    assert "PyPI does not serve" in err
    assert "v0.8.0" in err
    assert gh.calls == []


def test_a_version_pypi_lists_with_no_file_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    fake = backends(gh)
    fake.pypi_release = lambda _: {"urls": []}
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], fake, capsys)
    assert code == 1
    assert "PyPI does not serve" in err
    assert gh.calls == []


def test_an_existing_release_is_left_alone_and_the_run_is_green(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh(exists=True)
    code, out, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert (code, err) == (0, "")
    assert "already exists" in out
    assert gh.creates == []


def test_a_failed_release_lookup_is_not_taken_for_a_missing_release(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh(view_error="HTTP 401: Bad credentials")
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 1
    assert "v0.8.0" in err
    assert "Bad credentials" in err
    assert gh.creates == []


def test_a_tagged_tree_without_the_changelog_section_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path, section_for=lambda _: None)
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 1
    assert "v0.8.0" in err
    assert "no section" in err
    assert gh.creates == []  # and no fallback to generated notes


def test_notes_with_no_entry_are_refused_not_published_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    heading_only = backends(
        gh, generate=lambda request: section_text(request.version).split("\n\n")[0] + "\n"
    )
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], heading_only, capsys)
    assert code == 1
    assert "v0.8.0" in err
    assert "no entry" in err
    assert gh.creates == []


def test_one_differing_entry_fails_the_run_naming_the_tag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    drifted = backends(gh, generate=same_entries_generator("add another thing"))
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], drifted, capsys)
    assert code == 1
    assert "v0.8.0" in err
    assert "differs from the notes regenerated" in err
    assert gh.creates == []


def test_a_section_with_an_extra_entry_fails_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(
        tmp_path, section_for=lambda v: section_text(v) + "* **tools:** an extra ([abcdef0](u))\n"
    )
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 1
    assert "differs from the notes regenerated" in err
    assert gh.creates == []


@pytest.mark.parametrize(
    ("name", "mutate"),
    [
        ("an extra bullet line", lambda t: t + "\n- A fabricated change.\n"),
        ("added prose", lambda t: t + "\nThis release is also very secure.\n"),
        ("a wrong compare link", lambda t: t.replace("compare/v0.7.0", "compare/v0.1.0")),
        ("a missing heading date", lambda t: t.replace(f" ({UPLOAD_DAY})", "")),
        ("an impossible heading date", lambda t: t.replace(UPLOAD_DAY, "2026-13-45")),
        (
            "an extra paragraph under the heading",
            lambda t: t.replace("### Added", "Note.\n\n### Added"),
        ),
    ],
)
def test_any_difference_in_the_whole_section_stops_publication(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, mutate: Callable[[str], str]
) -> None:
    repo = make_release_repo(tmp_path, section_for=lambda v: mutate(section_text(v)))
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 1, name
    assert "v0.8.0" in err
    assert gh.creates == []


def test_a_section_that_differs_only_in_its_valid_date_still_publishes_verbatim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(
        tmp_path, section_for=lambda v: section_text(v).replace(UPLOAD_DAY, "2031-02-03")
    )
    gh = FakeGh()
    code, _, _ = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 0
    assert gh.body == section_text("0.8.0").replace(UPLOAD_DAY, "2031-02-03")


def test_a_legacy_version_is_never_published(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    code, _, err = run_main(repo, ["--tag", "v0.7.0"], backends(gh, served=("0.7.0",)), capsys)
    assert code == 1
    assert "legacy" in err
    assert "v0.7.0" in err
    assert gh.calls == []


def test_a_legacy_dry_run_prints_the_notes_headed_with_the_pypi_day(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    fake = backends(gh, served=("0.7.0",))
    fake.pypi_release = lambda _: {
        "urls": [{"upload_time_iso_8601": "2026-10-02T08:00:00.000000Z"}]
    }
    seen: list[rn.NotesRequest] = []

    def generate(request: rn.NotesRequest) -> str:
        seen.append(request)
        return section_text("0.7.0")

    fake.generate = generate
    code, out, err = run_main(repo, ["--tag", "v0.7.0", "--dry-run"], fake, capsys)
    assert (code, err) == (0, "")
    assert out == section_text("0.7.0").replace(UPLOAD_DAY, "2026-10-02")
    assert gh.calls == []
    assert seen[0].previous_tag is None
    assert seen[0].rev == "v0.7.0"


def test_a_legacy_dry_run_needs_pypi_to_serve_the_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    code, _, err = run_main(
        repo, ["--tag", "v0.7.0", "--dry-run"], backends(FakeGh(), served=()), capsys
    )
    assert code == 1
    assert "PyPI does not serve" in err


def test_dry_run_prints_the_body_and_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh()
    code, out, err = run_main(repo, ["--tag", "v0.8.0", "--dry-run"], backends(gh), capsys)
    assert (code, err) == (0, "")
    assert "Would create the Release v0.8.0 (--latest=true)" in out
    assert section_text("0.8.0") in out
    assert gh.creates == []


def test_a_failed_create_fails_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_release_repo(tmp_path)
    gh = FakeGh(create_error="HTTP 403: Resource not accessible")
    code, _, err = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 1
    assert "v0.8.0" in err
    assert "Resource not accessible" in err


# ---------------------------------------------------------------------------
# the latest flag: always explicit, from the version order
# ---------------------------------------------------------------------------


def _latest_flags(gh: FakeGh) -> list[str]:
    return [arg for create in gh.creates for arg in create if arg.startswith("--latest")]


def test_the_highest_tag_is_created_with_latest_true(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path, versions=("0.8.0", "0.9.0"))
    gh = FakeGh()
    code, _, _ = run_main(repo, ["--tag", "v0.9.0"], backends(gh), capsys)
    assert code == 0
    assert _latest_flags(gh) == ["--latest=true"]


def test_a_lower_tag_is_created_with_latest_false(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path, versions=("0.8.0", "0.9.0"))
    gh = FakeGh()
    code, _, _ = run_main(repo, ["--tag", "v0.8.0"], backends(gh), capsys)
    assert code == 0
    assert _latest_flags(gh) == ["--latest=false"]
    assert "--latest=true" not in gh.creates[0]


def test_latest_follows_the_version_not_the_tag_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # v0.10.0 is created before v0.9.0 and sorts below it as text, but it is the higher version.
    repo = make_release_repo(tmp_path, versions=("0.10.0", "0.9.0"))
    gh = FakeGh()
    run_main(repo, ["--tag", "v0.9.0"], backends(gh, served=("0.9.0", "0.10.0")), capsys)
    assert _latest_flags(gh) == ["--latest=false"]
    gh = FakeGh()
    run_main(repo, ["--tag", "v0.10.0"], backends(gh, served=("0.9.0", "0.10.0")), capsys)
    assert _latest_flags(gh) == ["--latest=true"]


def test_the_previous_tag_handed_to_the_generator_is_the_highest_below(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_release_repo(tmp_path, versions=("0.8.0", "0.9.0"))
    seen: list[rn.NotesRequest] = []

    def generate(request: rn.NotesRequest) -> str:
        seen.append(request)
        return section_text(request.version).replace(UPLOAD_DAY, "2000-01-01")

    run_main(repo, ["--tag", "v0.9.0", "--dry-run"], backends(FakeGh(), generate=generate), capsys)
    assert (seen[0].previous_tag, seen[0].tag, seen[0].rev) == ("v0.8.0", "v0.9.0", "v0.9.0")


# ---------------------------------------------------------------------------
# --changelog
# ---------------------------------------------------------------------------


def prep_repo(root: Path) -> Path:
    """A release branch ready for its prep commit: v0.7.0 tagged, a feat commit on top."""
    repo = new_repo(root)
    commit(repo, "chore: start", {"CHANGELOG.md": CHANGELOG_HEAD + CHANGELOG_LEGACY})
    git(repo, "tag", "v0.7.0")
    commit(repo, "feat(tools): add a thing")
    return repo


def prep_backends(entry: str = "add a thing") -> rn.Backends:
    return rn.Backends(
        generate=same_entries_generator(entry),
        pypi_release=pypi_serving(),
        gh=FakeGh(),
    )


def test_changelog_inserts_the_section_above_the_newest_and_changes_no_other_byte(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = prep_repo(tmp_path)
    before = (repo / "CHANGELOG.md").read_bytes()
    code, out, err = run_main(
        repo, ["--changelog", "0.8.0", "--date", "2026-11-20"], prep_backends(), capsys
    )
    assert (code, err) == (0, "")
    assert out == section_text("0.8.0")
    after = (repo / "CHANGELOG.md").read_bytes()
    expected = CHANGELOG_HEAD + section_text("0.8.0") + "\n" + CHANGELOG_LEGACY
    assert after == expected.encode()
    assert after.replace((section_text("0.8.0") + "\n").encode(), b"") == before


def test_changelog_leaves_crlf_and_non_ascii_bytes_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = prep_repo(tmp_path)
    legacy = CHANGELOG_LEGACY.replace("hand-written", "h\u00e4nd-written")
    raw = (CHANGELOG_HEAD + legacy).replace("\n", "\r\n").encode()
    (repo / "CHANGELOG.md").write_bytes(raw)
    run_main(repo, ["--changelog", "0.8.0", "--date", "2026-11-20"], prep_backends(), capsys)
    after = (repo / "CHANGELOG.md").read_bytes()
    head, _, tail = raw.partition(b"## [0.7.0]")
    assert after.startswith(head)
    assert after.endswith(b"## [0.7.0]" + tail)


def test_changelog_dry_run_prints_the_section_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = prep_repo(tmp_path)
    before = (repo / "CHANGELOG.md").read_bytes()
    code, out, _ = run_main(
        repo, ["--changelog", "0.8.0", "--date", "2026-11-20", "--dry-run"], prep_backends(), capsys
    )
    assert code == 0
    assert out == section_text("0.8.0")
    assert (repo / "CHANGELOG.md").read_bytes() == before


def test_changelog_refuses_a_version_that_already_has_a_section(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = prep_repo(tmp_path)
    args = ["--changelog", "0.8.0", "--date", "2026-11-20"]
    assert run_main(repo, args, prep_backends(), capsys)[0] == 0
    once = (repo / "CHANGELOG.md").read_bytes()
    code, _, err = run_main(repo, args, prep_backends(), capsys)
    assert code == 1
    assert "0.8.0" in err
    assert "already has a section" in err
    assert (repo / "CHANGELOG.md").read_bytes() == once


def test_changelog_refuses_notes_with_no_entry_naming_the_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = prep_repo(tmp_path)
    before = (repo / "CHANGELOG.md").read_bytes()
    fake = prep_backends()
    fake.generate = lambda request: section_text(request.version).split("\n\n")[0] + "\n"
    code, _, err = run_main(repo, ["--changelog", "0.8.0", "--date", "2026-11-20"], fake, capsys)
    assert code == 1
    assert "0.8.0" in err
    assert "no entry" in err
    assert (repo / "CHANGELOG.md").read_bytes() == before


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--changelog", "0.8.0"], "--date"),
        (["--changelog", "0.8.0", "--date", "20-11-2026"], "YYYY-MM-DD"),
        (["--changelog", "0.8.0", "--date", "2026-13-40"], "YYYY-MM-DD"),
        (["--changelog", "v0.8.0", "--date", "2026-11-20"], "X.Y.Z"),
        (["--changelog", "0.8", "--date", "2026-11-20"], "X.Y.Z"),
    ],
)
def test_changelog_refuses_a_bad_version_or_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    repo = prep_repo(tmp_path)
    before = (repo / "CHANGELOG.md").read_bytes()
    code, _, err = run_main(repo, argv, prep_backends(), capsys)
    assert code == 1
    assert message in err
    assert (repo / "CHANGELOG.md").read_bytes() == before


def test_changelog_uses_the_previous_tag_and_head(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = prep_repo(tmp_path)
    seen: list[rn.NotesRequest] = []

    def generate(request: rn.NotesRequest) -> str:
        seen.append(request)
        return section_text(request.version)

    fake = prep_backends()
    fake.generate = generate
    run_main(repo, ["--changelog", "0.8.0", "--date", "2026-11-20"], fake, capsys)
    assert (seen[0].previous_tag, seen[0].tag, seen[0].rev) == ("v0.7.0", "v0.8.0", "HEAD")


def test_the_two_modes_are_exclusive_and_one_is_required(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for argv in ([], ["--tag", "v0.8.0", "--changelog", "0.8.0"]):
        with pytest.raises(SystemExit) as raised:
            rn.main(argv, prep_backends())
        assert raised.value.code == 2
        capsys.readouterr()


def test_the_script_runs_as_a_program() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT), "--changelog", "0.8.0"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "--date" in result.stderr


# ---------------------------------------------------------------------------
# the real generator
# ---------------------------------------------------------------------------


def _node_dir() -> Path:
    assert NODE_DIR is not None
    return NODE_DIR


def _real_backends(gh: FakeGh, *served: str) -> rn.Backends:
    return rn.Backends(generate=rn.generate_with_node, pypi_release=pypi_serving(*served), gh=gh)


def _real_args(repo: Path, *extra: str) -> list[str]:
    return [
        "--repo-dir", str(repo), "--main-ref", "main", "--node-dir", str(_node_dir()),
        "--repository-url", FIXTURE_URL, *extra,
    ]  # fmt: skip


#: Run after the stdin reader, in the same program. ``setImmediate`` runs once the event loop
#: has made its first pass over pending I/O, so by then the reader has asked for its input and
#: is waiting for more; the line is the program saying so. A reader that fails, or that returns
#: before the end of its input, does not produce this line first.
WAITING = b"waiting\n"
READER_HARNESS = """
const pending = readStdin();
setImmediate(() => process.stdout.write("waiting\\n"));
process.stdout.write(await pending);
"""
#: Seconds a Node run of these tests may take. A run that is still going is killed and reaped.
NODE_DEADLINE = 30.0


@dataclass(frozen=True)
class ReaderRun:
    """What a Node process running the stdin reader did while its input arrived in two parts."""

    signal: bytes
    output: bytes
    errors: bytes
    returncode: int


def feed_reader_in_two_parts(reader: str, data: bytes, cut: int) -> ReaderRun:
    """Run ``reader`` in Node on a non-blocking pipe that carries ``data`` in two parts.

    The first ``cut`` bytes are in the pipe before the process starts. The pipe stays open
    until the process has said it is waiting; only then is the remainder written and the pipe
    closed. The process is killed after NODE_DEADLINE seconds, so a reader that never
    returns fails the test instead of hanging it.
    """
    read_end, write_end = os.pipe()
    os.set_blocking(read_end, False)
    with os.fdopen(write_end, "wb") as writer:
        writer.write(data[:cut])
        writer.flush()
        process = subprocess.Popen(  # noqa: S603
            ["node", "--input-type=module", "-e", reader + READER_HARNESS],  # noqa: S607
            stdin=read_end,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(read_end)
        assert process.stdout is not None
        assert process.stderr is not None
        watchdog = threading.Timer(NODE_DEADLINE, process.kill)
        watchdog.start()
        try:
            signal = process.stdout.readline()
            if signal == WAITING:
                writer.write(data[cut:])
            writer.close()
            output = process.stdout.read()
            errors = process.stderr.read()
            returncode = process.wait()
        finally:
            watchdog.cancel()
            process.kill()
            process.wait()
            process.stdout.close()
            process.stderr.close()
    return ReaderRun(signal=signal, output=output, errors=errors, returncode=returncode)


@real_generator
@needs_node_binary
@needs_pipe_blocking_mode
def test_the_stdin_reader_waits_for_a_writer_that_has_not_finished() -> None:
    # 128,000 bytes of strictly increasing numbers, so a lost, repeated or reordered piece shows
    # in the comparison; each number is followed by a three-byte character
    text = "".join(f"{number:05d}\u20ac" for number in range(16_000))
    data = text.encode("utf-8")
    # the first part is 806 bytes: it stops one byte into the 101st three-byte character
    cut = 8 * 100 + 6
    assert data[cut - 1 : cut] == "\u20ac".encode()[:1]
    run = feed_reader_in_two_parts(rn.NODE_READ_STDIN, data, cut)
    assert run.signal == WAITING, run.errors.decode()
    assert (run.errors, run.returncode) == (b"", 0)
    assert run.output == data


COMMITS = [
    ("feat(tools): add the thing", "feat"),
    ("fix(server): stop the crash", "fix"),
    ("perf(tools): speed up the scan", "perf"),
    ("docs(docs): reword the readme", "docs"),
    ("refactor(tools): split a function", "refactor"),
    ("test(tools): cover the edge", "test"),
    ("build(deps): raise a floor", "build"),
    ("ci(ci): pin a runner", "ci"),
    ("chore(release): 0.7.1", "chore"),
    ("chore(config): tidy", "chore"),
]


def _mapping_repo(root: Path) -> tuple[Path, dict[str, str]]:
    repo = new_repo(root)
    commit(repo, "chore: start", {"CHANGELOG.md": CHANGELOG_HEAD + CHANGELOG_LEGACY})
    git(repo, "tag", "v0.7.0")
    shas = {subject: commit(repo, subject) for subject, _ in COMMITS}
    return repo, shas


@real_generator
@needs_node
def test_each_type_lands_in_its_group_or_stays_hidden(tmp_path: Path) -> None:
    repo, shas = _mapping_repo(tmp_path)
    request = rn.NotesRequest(
        repo_dir=repo, node_dir=_node_dir(), repository_url=FIXTURE_URL,
        previous_tag="v0.7.0", tag="v0.8.0", version="0.8.0", rev="HEAD",
    )  # fmt: skip
    notes = rn.generate_with_node(request)
    heading = f"## [0.8.0]({FIXTURE_URL}/compare/v0.7.0...v0.8.0)"
    assert notes.startswith(heading)
    by_group: dict[str, list[str]] = {}
    for group, entry in rn.entries(notes):
        by_group.setdefault(group, []).append(entry)
    link = f"([{{short}}]({FIXTURE_URL}/commit/{{sha}}))"
    expected = {
        "### Added": ["* **tools:** add the thing"],
        "### Fixed": ["* **server:** stop the crash"],
        "### Changed": ["* **tools:** speed up the scan"],
    }
    assert set(by_group) == set(expected)
    for group, lines in expected.items():
        subject = {
            "### Added": COMMITS[0][0],
            "### Fixed": COMMITS[1][0],
            "### Changed": COMMITS[2][0],
        }[group]
        sha = shas[subject]
        assert by_group[group] == [f"{lines[0]} {link.format(short=sha[:7], sha=sha)}"]
    for subject, kind in COMMITS:
        if kind not in {"feat", "fix", "perf"}:
            assert subject.split(": ", 1)[1] not in notes


@real_generator
@needs_node
def test_a_breaking_change_shows_under_breaking_changes_whatever_its_type(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    commit(repo, "chore: start", {"CHANGELOG.md": CHANGELOG_HEAD + CHANGELOG_LEGACY})
    git(repo, "tag", "v0.7.0")
    commit(
        repo, "refactor(tools): drop an old argument\n\nBREAKING CHANGE: the old argument is gone."
    )
    request = rn.NotesRequest(
        repo_dir=repo, node_dir=_node_dir(), repository_url=FIXTURE_URL,
        previous_tag="v0.7.0", tag="v0.8.0", version="0.8.0", rev="HEAD",
    )  # fmt: skip
    notes = rn.generate_with_node(request)
    groups = {group for group, _ in rn.entries(notes)}
    assert "### \u26a0 BREAKING CHANGES" in groups
    assert "* the old argument is gone." in notes


def watch_node_stdin(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the size of the input of every Node run the script makes, and bound the run.

    Returns the list the sizes are appended to, one entry per run, each the UTF-8 byte length of
    the text handed to the process on stdin. The run itself is real and gives back the same
    ``CompletedProcess`` as ``subprocess.run`` does, but a timer kills the process once
    NODE_DEADLINE seconds have passed, however far the transfer has got, and the call then raises
    ``TimeoutExpired``. ``subprocess.run``'s own timeout cannot do that on Windows, where the
    input is written in full before the timeout is looked at.
    """
    real_run = subprocess.run
    sizes: list[int] = []

    # Other commands go to subprocess.run as they are. A Node run is carried out here instead,
    # on the contract below: the wrapper feeds the input itself, pipes the output of the process
    # and hands back its exit code without raising, and so stands in for subprocess.run only for
    # a call that asks for exactly that.
    def run(args: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:  # noqa: ANN401
        if args[0] != "node":
            return real_run(args, **kwargs)
        asked_for = {k: v for k, v in kwargs.items() if k not in {"cwd", "input"}}
        assert asked_for == {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "check": False,
        }
        sizes.append(len(kwargs["input"].encode("utf-8")))
        options = {k: v for k, v in kwargs.items() if k not in {"input", "capture_output", "check"}}
        expired = threading.Event()
        with subprocess.Popen(  # noqa: S603
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options
        ) as process:

            def give_up() -> None:
                expired.set()
                process.kill()

            watchdog = threading.Timer(NODE_DEADLINE, give_up)
            watchdog.start()
            try:
                output, errors = process.communicate(kwargs["input"])
            except BaseException:
                # an interrupt must not leave the process behind: Popen's own exit waits for it
                # only briefly and then lets go
                process.kill()
                process.wait()
                raise
            finally:
                watchdog.cancel()
        if expired.is_set():
            raise subprocess.TimeoutExpired(args, NODE_DEADLINE)
        return subprocess.CompletedProcess(args, process.returncode, output, errors)

    monkeypatch.setattr(subprocess, "run", run)
    return sizes


@real_generator
@needs_node
def test_every_commit_of_a_list_far_larger_than_a_pipe_buffer_reaches_the_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = new_repo(tmp_path)
    commit(repo, "chore: start", {"CHANGELOG.md": CHANGELOG_HEAD + CHANGELOG_LEGACY})
    git(repo, "tag", "v0.7.0")
    # The padding is in the bodies, which the notes never show, so every commit keeps a visible
    # type and a subject of its own: a commit lost anywhere in the list changes the entries.
    padding = "\n".join(f"line {n:03d} of the body: " + "filler " * 8 for n in range(100))
    expected = []
    for number in range(40):
        kind, group = ("feat", "### Added") if number % 2 == 0 else ("fix", "### Fixed")
        subject = f"{kind}(tools): change number {number:03d}"
        sha = commit(repo, f"{subject}\n\n{padding}")
        link = f"([{sha[:7]}]({FIXTURE_URL}/commit/{sha}))"
        expected.append((group, f"* **tools:** change number {number:03d} {link}"))
    request = rn.NotesRequest(
        repo_dir=repo, node_dir=_node_dir(), repository_url=FIXTURE_URL,
        previous_tag="v0.7.0", tag="v0.8.0", version="0.8.0", rev="HEAD",
    )  # fmt: skip
    sizes = watch_node_stdin(monkeypatch)
    notes = rn.generate_with_node(request)
    # what Node was given, not what git holds: the one run read well above 64 KiB of input
    assert len(sizes) == 1
    assert sizes[0] > 4 * 64 * 1024, sizes
    assert rn.entries(notes) == sorted(expected)


def _require_history_tags() -> None:
    """Skip unless REPO_ROOT is a git work tree that has the tags v0.6.0 and v0.7.0.

    Run from the test body, never at import: an sdist or a ``git archive`` extract has no
    history, and collection must not fail there.
    """
    top = subprocess.run(  # noqa: S603
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--show-toplevel"],  # noqa: S607
        check=False,
        capture_output=True,
        text=True,
    )
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != REPO_ROOT:
        pytest.skip("this is not a git work tree, so the release history is not available")
    for tag in ("v0.6.0", "v0.7.0"):
        if tag not in git(REPO_ROOT, "tag", "--list", tag):
            pytest.skip(f"the tag {tag} is not in this checkout")


@real_generator
@needs_node
@pytest.mark.parametrize(("tag", "day"), [("v0.6.0", "2026-08-11"), ("v0.7.0", "2026-10-02")])
def test_dry_run_reproduces_the_published_notes_of_the_legacy_versions(
    capsys: pytest.CaptureFixture[str], tag: str, day: str
) -> None:
    _require_history_tags()
    version = tag[1:]
    fake = _real_backends(FakeGh(), version)
    fake.pypi_release = lambda _: {
        "urls": [{"upload_time_iso_8601": "2001-01-01T00:00:00.000000Z"}]
    }
    code, out, err = run_main(
        REPO_ROOT,
        ["--tag", tag, "--dry-run", "--node-dir", str(_node_dir())],
        fake,
        capsys,
    )
    assert (code, err) == (0, "")
    published = (DATA / f"{tag}.md").read_text(encoding="utf-8")
    heading, _, body = out.partition("\n")
    published_heading, _, published_body = published.partition("\n")
    # apart from the date, and the one hard wrap that was joined when the Release was written
    assert heading == published_heading.replace(day, "2001-01-01")
    assert body.split() == published_body.split()


@real_generator
@needs_node
def test_changelog_then_release_round_trip_with_the_real_generator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, _ = _mapping_repo(tmp_path)
    original = (repo / "CHANGELOG.md").read_bytes()
    code, section, err = run_main(
        repo, _real_args(repo, "--changelog", "0.8.0", "--date", "2026-11-20"), rn.Backends(
            generate=rn.generate_with_node, pypi_release=pypi_serving(), gh=FakeGh()
        ), capsys,
    )  # fmt: skip
    assert (code, err) == (0, "")
    written = (repo / "CHANGELOG.md").read_bytes()
    assert written.replace((section + "\n").encode(), b"") == original
    assert written.index(b"## [0.8.0]") < written.index(b"## [0.7.0]")
    assert section.splitlines()[0].endswith("/compare/v0.7.0...v0.8.0) (2026-11-20)")
    # the prep commit, of a hidden type, is not an entry of its own section
    commit(repo, "chore(release): 0.8.0")
    git(repo, "tag", "v0.8.0")
    # a second run for the same version is refused
    again = run_main(
        repo, _real_args(repo, "--changelog", "0.8.0", "--date", "2026-11-21"),
        _real_backends(FakeGh()), capsys,
    )  # fmt: skip
    assert again[0] == 1
    assert "already has a section" in again[2]
    # the Release body is that section, and the drift check accepts it
    gh = FakeGh()
    code, _, err = run_main(
        repo, _real_args(repo, "--tag", "v0.8.0"), _real_backends(gh, "0.8.0"), capsys
    )
    assert (code, err) == (0, "")
    assert gh.body == section
    assert "release prep" not in section
    assert "0.8.0" not in section.split("\n", 1)[1]  # nothing in the entries names the prep commit


@real_generator
@needs_node
def test_a_hand_edited_section_fails_the_release_naming_the_tag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, _ = _mapping_repo(tmp_path)
    run_main(
        repo, _real_args(repo, "--changelog", "0.8.0", "--date", "2026-11-20"),
        _real_backends(FakeGh()), capsys,
    )  # fmt: skip
    text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    commit(
        repo,
        "chore(release): 0.8.0",
        {"CHANGELOG.md": text.replace("stop the crash", "stop a crash")},
    )
    git(repo, "tag", "v0.8.0")
    gh = FakeGh()
    code, _, err = run_main(
        repo, _real_args(repo, "--tag", "v0.8.0"), _real_backends(gh, "0.8.0"), capsys
    )
    assert code == 1
    assert "v0.8.0" in err
    assert gh.creates == []


def test_a_missing_generator_install_is_reported_with_the_install_command(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    repo = prep_repo(tmp_path)
    request = rn.NotesRequest(
        repo_dir=repo, node_dir=tmp_path, repository_url=FIXTURE_URL,
        previous_tag="v0.7.0", tag="v0.8.0", version="0.8.0", rev="HEAD",
    )  # fmt: skip
    with pytest.raises(rn.NotesError, match="npm install --no-save") as raised:
        rn.generate_with_node(request)
    for name, pin in rn.NODE_PINS.items():
        assert f"{name}@{pin}" in str(raised.value)
