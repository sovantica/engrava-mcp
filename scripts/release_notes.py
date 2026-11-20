#!/usr/bin/env python3
"""Release notes for engrava-mcp: the GitHub Release body and the CHANGELOG section.

Two modes, both built on the same notes generator as the engrava library
(@semantic-release/release-notes-generator with the conventionalcommits preset), so a
Release and a CHANGELOG section list the same entries in the same format.

Release mode, run by the Release workflow after a version is on PyPI::

    python scripts/release_notes.py --tag vX.Y.Z [--dry-run]

It refuses a tag that does not exist, is not reachable from main, or whose version PyPI does
not serve. For a version from 0.8.0 on the Release body is that version's CHANGELOG section
in the tagged tree, after a check that its entries equal the notes regenerated over
``previous tag..this tag``. Versions up to 0.7.0 are legacy: their Releases already exist, so
only ``--dry-run`` is accepted for them, and it prints the generated notes headed with the day
PyPI received the version. ``--dry-run`` creates nothing.

CHANGELOG mode, run once in the release-prep commit::

    python scripts/release_notes.py --changelog X.Y.Z --date YYYY-MM-DD [--dry-run]

It generates the section over ``previous tag..HEAD`` and inserts it into CHANGELOG.md above the
newest section. Every other byte of the file stays as it was.

The notes generator is a Node program. Install the pinned packages (NODE_PINS below) with
npm into the directory named by --node-dir, which defaults to the repository root.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

REPOSITORY_URL = "https://github.com/sovantica/engrava-mcp"
PYPI_PROJECT = "engrava-mcp"

#: The highest version whose CHANGELOG section was written by hand and whose Release was
#: created by hand. The Release job never publishes a version up to and including this one.
LEGACY_LAST_VERSION = (0, 7, 0)

#: The npm packages the generator needs, at exact versions. The Release workflow installs
#: the same pair; a test keeps the two in step.
NODE_PINS = {
    "@semantic-release/release-notes-generator": "14.1.1",
    "conventional-changelog-conventionalcommits": "8.0.0",
}

#: A copy of the ``presetConfig.types`` of the release-notes-generator entry in the engrava
#: library's ``.releaserc.json`` (https://github.com/sovantica/engrava). It is a second copy
#: of a value that moves with that file: change it only to follow engrava, and a test pins
#: every entry. Hidden types never appear in the notes.
PRESET_TYPES: tuple[dict[str, Any], ...] = (
    {"type": "feat", "section": "Added"},
    {"type": "fix", "section": "Fixed"},
    {"type": "perf", "section": "Changed"},
    {"type": "docs", "section": "Documentation", "hidden": True},
    {"type": "refactor", "section": "Changed", "hidden": True},
    {"type": "test", "section": "Tests", "hidden": True},
    {"type": "build", "section": "Build", "hidden": True},
    {"type": "ci", "section": "CI", "hidden": True},
    {"type": "chore", "section": "Chore", "hidden": True},
)

_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_HEADING_DATE_RE = re.compile(r"^(## \[.*\]\(.*\)) \((\d{4}-\d{2}-\d{2})\)", re.MULTILINE)
_SECTION_START_RE = re.compile(r"^## \[", re.MULTILINE)

#: The Node function that reads the program's input: all of stdin, up to its end. It waits for
#: a writer that has not finished. A synchronous read of file descriptor 0 does not: it fails
#: with EAGAIN when the pipe is non-blocking and momentarily empty, which a long input makes
#: likely. Chunks are joined as bytes and decoded once, so a character that is split between
#: two chunks stays whole. It is a constant of its own so that a test can run it alone.
NODE_READ_STDIN = """
async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}
"""

_NODE_PROGRAM = (
    'import { generateNotes } from "@semantic-release/release-notes-generator";\n'
    + NODE_READ_STDIN
    + """
const input = JSON.parse(await readStdin());
const logger = { log() {}, error: console.error, warn: console.error };
const notes = await generateNotes(
  { preset: "conventionalcommits", presetConfig: { types: input.types } },
  {
    cwd: process.cwd(),
    env: {},
    logger,
    commits: input.commits,
    options: { repositoryUrl: input.repositoryUrl },
    lastRelease: input.lastTag
      ? { gitTag: input.lastTag, version: input.lastTag.slice(1) }
      : {},
    nextRelease: { gitTag: input.tag, version: input.version },
  },
);
process.stdout.write(notes);
"""
)


_NO_ENTRY = "no entry: no feat, fix or perf commit and no breaking change"


class NotesError(Exception):
    """A refusal: the run must stop and say why."""


@dataclass(frozen=True)
class NotesRequest:
    """What the generator needs to write the notes of one version."""

    repo_dir: Path
    node_dir: Path
    repository_url: str
    previous_tag: str | None
    tag: str
    version: str
    rev: str


@dataclass
class Backends:
    """The outside world, replaceable in tests: notes generator, PyPI and the gh CLI."""

    generate: Callable[[NotesRequest], str]
    pypi_release: Callable[[str], dict[str, Any] | None]
    gh: Callable[[Sequence[str]], subprocess.CompletedProcess[str]]
    out: list[str] = field(default_factory=list)


def parse_version(text: str) -> tuple[int, int, int] | None:
    """Return (major, minor, patch) for ``X.Y.Z``, or None when it is not that shape."""
    match = _VERSION_RE.match(text)
    if match is None:
        return None
    return int(match[1]), int(match[2]), int(match[3])


def parse_tag(tag: str) -> tuple[int, int, int] | None:
    """Return (major, minor, patch) for ``vX.Y.Z``, or None when it is not that shape."""
    match = _TAG_RE.match(tag)
    if match is None:
        return None
    return int(match[1]), int(match[2]), int(match[3])


def _run(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        list(args),
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run(["git", "-C", str(repo_dir), *args])


def _git_out(repo_dir: Path, *args: str) -> str:
    result = _git(repo_dir, *args)
    if result.returncode != 0:
        msg = f"git {' '.join(args)} failed: {result.stderr.strip()}"
        raise NotesError(msg)
    return result.stdout


def version_tags(repo_dir: Path) -> list[tuple[tuple[int, int, int], str]]:
    """Every ``vX.Y.Z`` tag, lowest version first. Ordered by version, never by date."""
    names = _git_out(repo_dir, "tag", "--list", "v*").split()
    found = [(parsed, name) for name in names if (parsed := parse_tag(name)) is not None]
    return sorted(found)


def previous_tag(repo_dir: Path, version: tuple[int, int, int]) -> str | None:
    """Return the highest version tag below ``version``, or None when there is none."""
    below = [name for parsed, name in version_tags(repo_dir) if parsed < version]
    return below[-1] if below else None


def generate_with_node(request: NotesRequest) -> str:
    """Write the notes with the real generator, over ``previous_tag..rev``."""
    revision_range = (
        f"{request.previous_tag}..{request.rev}" if request.previous_tag else request.rev
    )
    raw = _git_out(request.repo_dir, "log", "--format=%H%x1f%B%x1e", revision_range)
    commits = []
    for chunk in raw.split("\x1e"):
        stripped = chunk.strip()
        if not stripped:
            continue
        sha, _, message = stripped.partition("\x1f")
        commits.append(
            {"hash": sha, "message": message, "commit": {"long": sha, "short": sha[:7]}},
        )
    payload = json.dumps(
        {
            "types": list(PRESET_TYPES),
            "commits": commits,
            "repositoryUrl": request.repository_url + ".git",
            "lastTag": request.previous_tag,
            "tag": request.tag,
            "version": request.version,
        },
    )
    result = _run(
        ["node", "--input-type=module", "-e", _NODE_PROGRAM],
        cwd=request.node_dir,
        stdin=payload,
    )
    if result.returncode != 0:
        pins = " ".join(f"{name}@{pin}" for name, pin in NODE_PINS.items())
        msg = (
            f"the notes generator failed in {request.node_dir}: {result.stderr.strip()}\n"
            f"install it there with: npm install --no-save --no-package-lock {pins}"
        )
        raise NotesError(msg)
    return result.stdout.strip("\n") + "\n"


def fetch_pypi_release(version: str) -> dict[str, Any] | None:
    """Read PyPI's JSON for one release. None when PyPI has no such version."""
    url = f"https://pypi.org/pypi/{PYPI_PROJECT}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data: dict[str, Any] = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:  # noqa: PLR2004
            return None
        msg = f"could not read {url}: HTTP {error.code}"
        raise NotesError(msg) from error
    except (urllib.error.URLError, TimeoutError) as error:
        msg = f"could not read {url}: {error}"
        raise NotesError(msg) from error
    return data


def run_gh(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run the gh CLI. The token comes from the environment (GH_TOKEN)."""
    return _run(["gh", *args])


def default_backends(node_override: Callable[[NotesRequest], str] | None = None) -> Backends:
    """Return the real generator, PyPI and gh."""
    return Backends(
        generate=node_override or generate_with_node,
        pypi_release=fetch_pypi_release,
        gh=run_gh,
    )


def pypi_day(release: dict[str, Any]) -> str | None:
    """Return the day (YYYY-MM-DD) PyPI received the first file of a release, or None."""
    stamps = [
        str(item["upload_time_iso_8601"])
        for item in release.get("urls", [])
        if item.get("upload_time_iso_8601")
    ]
    return min(stamps)[:10] if stamps else None


def with_heading_date(notes: str, date: str) -> str:
    """Put ``date`` in the heading line of ``notes`` in place of the day it was generated."""
    replaced, count = _HEADING_DATE_RE.subn(rf"\1 ({date})", notes, count=1)
    if count != 1:
        msg = "the generated notes have no dated heading to set the date in"
        raise NotesError(msg)
    return replaced


def entries(notes: str) -> list[tuple[str, str]]:
    """Return the (group heading, entry text) pairs of generated notes, in a canonical order.

    An entry is a ``* `` bullet with the lines that continue it. The heading line and its
    date are not entries, so a section and notes regenerated later compare equal when they
    list the same changes.
    """
    found: list[tuple[str, str]] = []
    group = ""
    current: list[str] = []

    def flush() -> None:
        if current:
            found.append((group, "\n".join(current)))
            current.clear()

    for line in notes.splitlines():
        if line.startswith("### "):
            flush()
            group = line
        elif line.startswith("* "):
            flush()
            current.append(line)
        elif current and line.strip():
            current.append(line)
        else:
            flush()
    flush()
    return sorted(found)


def changelog_section(text: str, version: str) -> str | None:
    """Return the CHANGELOG section of ``version`` (heading through its last line), or None."""
    heading = re.compile(rf"^## \[{re.escape(version)}\]", re.MULTILINE)
    start = heading.search(text)
    if start is None:
        return None
    following = _SECTION_START_RE.search(text, start.end())
    end = following.start() if following else len(text)
    return text[start.start() : end].rstrip("\n") + "\n"


def insert_section(text: str, section: str) -> str:
    """Insert ``section`` above the newest section of ``text``; nothing else changes."""
    body = section.rstrip("\n") + "\n\n"
    first = _SECTION_START_RE.search(text)
    if first is None:
        return text.rstrip("\n") + "\n\n" + body.rstrip("\n") + "\n"
    return text[: first.start()] + body + text[first.start() :]


def _read_changelog(repo_dir: Path) -> str:
    return (repo_dir / "CHANGELOG.md").read_bytes().decode("utf-8")


def write_changelog_section(
    version: str,
    date: str | None,
    *,
    repo_dir: Path,
    node_dir: Path,
    repository_url: str,
    dry_run: bool,
    backends: Backends,
) -> str:
    """Generate the section of ``version`` and insert it into CHANGELOG.md.

    Returns the section. With ``dry_run`` nothing is written.
    """
    parsed = parse_version(version)
    if parsed is None:
        msg = f"{version!r} is not a version of the form X.Y.Z"
        raise NotesError(msg)
    if date is None:
        msg = "--changelog needs --date YYYY-MM-DD"
        raise NotesError(msg)
    try:
        datetime.date.fromisoformat(date)
    except ValueError as error:
        msg = f"{date!r} is not a date of the form YYYY-MM-DD"
        raise NotesError(msg) from error
    existing = _read_changelog(repo_dir)
    if changelog_section(existing, version) is not None:
        msg = f"CHANGELOG.md already has a section for {version}; sections are not regenerated"
        raise NotesError(msg)
    notes = backends.generate(
        NotesRequest(
            repo_dir=repo_dir,
            node_dir=node_dir,
            repository_url=repository_url,
            previous_tag=previous_tag(repo_dir, parsed),
            tag=f"v{version}",
            version=version,
            rev="HEAD",
        ),
    )
    if not entries(notes):
        msg = f"the notes for {version} have {_NO_ENTRY}"
        raise NotesError(msg)
    section = with_heading_date(notes, date)
    if not dry_run:
        updated = insert_section(existing, section)
        (repo_dir / "CHANGELOG.md").write_bytes(updated.encode("utf-8"))
    return section


def _gh_release_exists(tag: str, backends: Backends) -> bool:
    result = backends.gh(["release", "view", tag, "--json", "tagName"])
    if result.returncode == 0:
        return True
    if "release not found" in result.stderr.lower():
        return False
    msg = f"could not look up the Release of {tag}: {result.stderr.strip()}"
    raise NotesError(msg)


def _verified_section(request: NotesRequest, backends: Backends) -> str:
    """Return the CHANGELOG section of the tagged tree, checked against regenerated notes."""
    tag = request.tag
    text = _git_out(request.repo_dir, "show", f"refs/tags/{tag}:CHANGELOG.md")
    section = changelog_section(text, request.version)
    if section is None:
        msg = f"CHANGELOG.md in the tree of {tag} has no section for {request.version}"
        raise NotesError(msg)
    generated = backends.generate(request)
    if not entries(generated):
        msg = f"the notes for {tag} have {_NO_ENTRY}"
        raise NotesError(msg)
    # The whole section must equal the regenerated notes: every line, the compare link and
    # any text the generator did not write. Only the heading date comes from the section
    # (the generator stamps the day it ran), and it must be a real date.
    match = _HEADING_DATE_RE.match(section)
    if match is None:
        msg = f"the CHANGELOG section of {tag} has no dated heading"
        raise NotesError(msg)
    try:
        datetime.date.fromisoformat(match[2])
    except ValueError as error:
        msg = f"the CHANGELOG section of {tag} has an invalid heading date {match[2]!r}"
        raise NotesError(msg) from error
    expected = with_heading_date(generated, match[2]).rstrip("\n") + "\n"
    if section.rstrip("\n") + "\n" != expected:
        msg = (
            f"the CHANGELOG section of {tag} differs from the notes regenerated over "
            f"{request.previous_tag}..{tag}"
        )
        raise NotesError(msg)
    return section


def publish_release(
    tag: str,
    *,
    repo_dir: Path,
    node_dir: Path,
    repository_url: str,
    main_ref: str,
    dry_run: bool,
    backends: Backends,
) -> int:
    """Create the GitHub Release of ``tag``, or print what would be created.

    Returns the process exit code; a refusal raises NotesError instead.
    """
    parsed = parse_tag(tag)
    if parsed is None:
        msg = f"{tag!r} is not a release tag of the form vX.Y.Z"
        raise NotesError(msg)
    version = tag[1:]
    if _git(repo_dir, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}").returncode:
        msg = f"the tag {tag} does not exist"
        raise NotesError(msg)
    previous = previous_tag(repo_dir, parsed)
    request = NotesRequest(
        repo_dir=repo_dir,
        node_dir=node_dir,
        repository_url=repository_url,
        previous_tag=previous,
        tag=tag,
        version=version,
        rev=tag,
    )

    if parsed <= LEGACY_LAST_VERSION:
        return _legacy(tag, version, request, dry_run=dry_run, backends=backends)

    if _git(repo_dir, "merge-base", "--is-ancestor", f"refs/tags/{tag}", main_ref).returncode:
        msg = f"the tag {tag} is not reachable from {main_ref}"
        raise NotesError(msg)
    served = backends.pypi_release(version)
    if served is None or pypi_day(served) is None:
        msg = f"PyPI does not serve {PYPI_PROJECT} {version} (tag {tag})"
        raise NotesError(msg)
    if _gh_release_exists(tag, backends):
        backends.out.append(f"The Release of {tag} already exists; leaving it alone.")
        return 0

    section = _verified_section(request, backends)

    highest = version_tags(repo_dir)[-1][1]
    latest = f"--latest={'true' if tag == highest else 'false'}"
    if dry_run:
        backends.out.append(f"Would create the Release {tag} ({latest}) with this body:\n")
        backends.out.append(section)
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        notes_file = Path(scratch) / "notes.md"
        notes_file.write_text(section, encoding="utf-8")
        created = backends.gh(
            [
                "release",
                "create",
                tag,
                "--verify-tag",
                "--title",
                tag,
                "--notes-file",
                str(notes_file),
                latest,
            ],
        )
    if created.returncode != 0:
        msg = f"could not create the Release of {tag}: {created.stderr.strip()}"
        raise NotesError(msg)
    backends.out.append(f"Created the Release {tag} ({latest}).")
    return 0


def _legacy(
    tag: str,
    version: str,
    request: NotesRequest,
    *,
    dry_run: bool,
    backends: Backends,
) -> int:
    if not dry_run:
        msg = (
            f"{tag} is a legacy version (up to 0.7.0): its Release was written by hand, "
            "and the job never publishes it"
        )
        raise NotesError(msg)
    served = backends.pypi_release(version)
    day = pypi_day(served) if served is not None else None
    if day is None:
        msg = f"PyPI does not serve {PYPI_PROJECT} {version} (tag {tag})"
        raise NotesError(msg)
    backends.out.append(with_heading_date(backends.generate(request), day))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tag", help="create (or with --dry-run, print) the Release of vX.Y.Z")
    mode.add_argument(
        "--changelog", metavar="X.Y.Z", help="insert this version's CHANGELOG section"
    )
    parser.add_argument("--date", help="heading date of the section, YYYY-MM-DD (with --changelog)")
    parser.add_argument("--dry-run", action="store_true", help="print the notes and create nothing")
    parser.add_argument(
        "--repo-dir", type=Path, default=here, help="the repository (default: this one)"
    )
    parser.add_argument(
        "--node-dir",
        type=Path,
        default=None,
        help="directory holding node_modules with the pinned generator (default: the repository)",
    )
    parser.add_argument("--repository-url", default=REPOSITORY_URL)
    parser.add_argument(
        "--main-ref", default="origin/main", help="the ref a tag must be reachable from"
    )
    return parser


def main(argv: Sequence[str] | None = None, backends: Backends | None = None) -> int:
    """Run the command line; the exit code is 0 only when the work was done or correctly skipped."""
    args = build_parser().parse_args(argv)
    backends = backends or default_backends()
    repo_dir: Path = args.repo_dir
    node_dir: Path = args.node_dir or repo_dir
    try:
        if args.changelog is not None:
            section = write_changelog_section(
                args.changelog,
                args.date,
                repo_dir=repo_dir,
                node_dir=node_dir,
                repository_url=args.repository_url,
                dry_run=args.dry_run,
                backends=backends,
            )
            backends.out.append(section)
            code = 0
        else:
            code = publish_release(
                args.tag,
                repo_dir=repo_dir,
                node_dir=node_dir,
                repository_url=args.repository_url,
                main_ref=args.main_ref,
                dry_run=args.dry_run,
                backends=backends,
            )
    except NotesError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    sys.stdout.write("\n".join(backends.out).rstrip("\n") + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
