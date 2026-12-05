"""The contributor documents say, positively, how the CHANGELOG is made.

``BRANCHING.md``, ``CLAUDE.md`` and ``.github/copilot-instructions.md`` are rendered from a
shared template and ``CONTRIBUTING.md`` is written by hand; all four must say the same thing:
each new section is generated at release prep by the notes script, and an entry is corrected
in its commit message. Checking only that the old wording is gone would pass with the guidance
deleted, so each required sentence is checked as well.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["BRANCHING.md", "CLAUDE.md", ".github/copilot-instructions.md", "CONTRIBUTING.md"]
GENERATED_AT_PREP = "generated at release prep by the notes script"
CORRECTED_IN_COMMIT = "corrected in its commit message"


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", DOCS)
def test_the_doc_says_the_section_is_generated_at_release_prep_by_the_notes_script(
    name: str,
) -> None:
    assert GENERATED_AT_PREP in _read(name)


@pytest.mark.parametrize("name", DOCS)
def test_the_doc_says_an_entry_is_corrected_in_its_commit_message(name: str) -> None:
    assert CORRECTED_IN_COMMIT in _read(name)


@pytest.mark.parametrize("name", DOCS)
def test_the_doc_no_longer_calls_the_changelog_hand_made(name: str) -> None:
    text = _read(name)
    assert "hand-maintained" not in text
    assert "hand-written" not in text


@pytest.mark.parametrize("name", DOCS)
def test_the_doc_names_the_script_that_exists(name: str) -> None:
    assert "scripts/release_notes.py" in _read(name)
    assert (ROOT / "scripts" / "release_notes.py").is_file()


def test_branching_says_how_to_generate_and_that_the_forward_merge_is_never_a_squash() -> None:
    text = _read("BRANCHING.md")
    assert "python scripts/release_notes.py --changelog X.Y.Z --date YYYY-MM-DD" in text
    assert "`chore(release): X.Y.Z`" in text
    assert "as a merge commit with a `chore(release)` subject, never a squash" in text
    assert "drop the generated section and generate it again" in text


def test_claude_md_holds_the_per_commit_rule_not_the_one_line_per_release_rule() -> None:
    text = _read("CLAUDE.md")
    assert "the subject of a `feat`, `fix` or `perf` commit, or a `BREAKING CHANGE` footer" in text
    assert "fold them into one commit before it reaches the release branch" in text
    assert "each commit subject reads as one entry" in text
    assert "Bug fixes and stability improvements." not in text
    assert "Group fixes; don't enumerate them." not in text
    assert "Do not hand-write or hand-edit a section" in text


def test_contributing_asks_for_a_one_line_commit_subject_and_no_changelog_edit() -> None:
    text = _read("CONTRIBUTING.md")
    assert "Do not edit the CHANGELOG in your PR" in text
    assert "the subject of a `feat`, `fix` or `perf` commit as the one-line entry" in text


def test_the_changelog_header_says_which_sections_are_generated() -> None:
    header = _read("CHANGELOG.md").split("\n## [", 1)[0]
    assert "Sections from 0.8.0 on are generated from the commit messages" in header
    assert "scripts/release_notes.py" in header
    assert "earlier sections were written by hand" in header


def test_the_hand_written_sections_stay_in_the_changelog() -> None:
    text = _read("CHANGELOG.md")
    for version in ("0.7.0", "0.6.0", "0.5.1", "0.5.0"):
        assert text.count(f"\n## [{version}]\n") == 1
