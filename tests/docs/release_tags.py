"""The release tags of the checkout, listed once by a checked command, and what is asked of them.

The compatibility table of the README has a row for each minor version. Every release tag of the
checkout must have the row of its minor, and every row must agree with the tags it has. The list
comes from one bounded ``git`` command whose failure is a failure: an empty list is only ever the
answer of a query that succeeded.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from tests.docs.harness import resolve_system_tool
from tests.docs.installer_run import run_command

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

#: A release tag, ``vX.Y.Z`` exactly: a pre-release such as ``v0.8.0rc1`` is not one.
RELEASE_TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)")

#: How long the one ``git`` command that lists the tags may take.
GIT_TIMEOUT_SECONDS = 60.0


def list_tags(repository: Path, env: Mapping[str, str], work: Path) -> list[str]:
    """Every tag of a repository, from one ``git tag --list`` that is checked and bounded.

    Raises:
        AssertionError: When the command fails, or does not finish in time. A query that failed is
            never an empty list of tags.

    """
    listed = run_command(
        [resolve_system_tool("git"), "-C", repository, "tag", "--list"],
        env,
        work,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    return listed.stdout.split()


def release_tags(tags: Sequence[str]) -> list[str]:
    """The release tags among ``tags``, in the order given."""
    return [tag for tag in tags if RELEASE_TAG.fullmatch(tag)]


def release_tags_of_minor(tags: Sequence[str], minor: int) -> list[str]:
    """Return the release tags (``v0.<minor>.<patch>``) among ``tags``, a pre-release excluded.

    Args:
        tags: Tag names.
        minor: The minor version of the compatibility row.

    Returns:
        The tags that match a release tag exactly and carry that minor, in the order given.

    """
    return [
        tag
        for tag in tags
        if (found := RELEASE_TAG.fullmatch(tag)) and found.groups()[:2] == ("0", str(minor))
    ]


def tags_without_row(tags: Sequence[str], minors: Collection[int]) -> list[str]:
    """The release tags whose minor has no row in the compatibility table.

    A tag of another major version has no row either, since the table is for ``0.N`` releases.
    """
    missing = []
    for tag in release_tags(tags):
        found = RELEASE_TAG.fullmatch(tag)
        assert found is not None
        if int(found[1]) != 0 or int(found[2]) not in minors:
            missing.append(tag)
    return missing
