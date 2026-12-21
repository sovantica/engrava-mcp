"""Keep ``README.md``, ``CONTRIBUTING.md`` and ``SECURITY.md`` to keyboard characters.

These three files are the Markdown the repository writes for its users. They are read on GitHub
and PyPI, and a dash, a curly quote or an invisible space that an editor or an assistant slips in
there is copied into terminals and search boxes where it does not belong. The tests below scan
exactly these three files, at the repository root and nowhere else, for the characters that a
keyboard has a plain replacement for:

* the dashes (figure, en, em, horizontal bar), replaced by ``-`` or by rewriting the sentence;
* the curly single and double quotes (and the low and reversed forms), replaced by ``'`` and ``"``;
* the ellipsis character, replaced by three dots;
* the arrows (every arrow block, the dingbat and symbol arrows included), replaced by ``->`` or
  by words;
* the bullet marks and the middle dot, replaced by a ``-`` or ``*`` list marker. A bullet mark
  is any character whose Unicode name contains BULLET, in any block, plus the explicit
  geometric list markers (the small squares U+25AA-25AB and the circles U+25CB-25CF) and the
  bullet operator and dot operator;
* the multiplication sign and the not-equal, less-or-equal and greater-or-equal signs, replaced
  by ``x``, ``!=``, ``<=`` and ``>=``;
* the non-breaking and other fixed-width spaces, and the invisible characters (zero-width space
  and joiners, the byte order mark, the soft hyphen, the word joiner), which are never written.

The multiplication and comparison signs are a deliberate extension of the rule's own list: those
four characters have an ASCII spelling that a person types in prose. Other mathematical signs
(identical-to, similar-to and the like) carry an exact meaning that ASCII does not, so they are
not flagged.

The boundary of the bullet marks is the one above and no wider. Shapes such as the triangles, the
diamonds and the squares U+25A0 and U+2B1B carry other meaning (a state, a size, a symbol), so
they are not flagged. The keyboard-key symbols U+2B7E-2B7F and U+2B90-2B93 are not flagged
either: they are not arrows in any sense a sentence uses, and have no ASCII spelling.

Code, comments, tests, the CHANGELOG (a record of what was published) and the agent files are not
scanned. The character class is written as code points, so that this file is itself plain ASCII.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path
from typing import NamedTuple

import pytest

#: Repository root, located from this test file's path (never hardcoded).
REPO_ROOT = Path(__file__).resolve().parent.parent

#: The files the check covers, relative to the repository root. Nothing else is scanned.
KEYBOARD_FILES = ("README.md", "CONTRIBUTING.md", "SECURITY.md")


class _Span(NamedTuple):
    """An inclusive range of code points that a keyboard does not type, and what it is called."""

    first: int
    last: int
    kind: str
    #: When set, only the characters of the range whose Unicode name holds this word are in the
    #: class. It is used for the blocks that mix arrows with other symbols.
    name_has: str = ""


#: The character class, one range per family; the names in a finding come from ``unicodedata``.
FORBIDDEN = (
    _Span(0x00A0, 0x00A0, "non-breaking space"),
    _Span(0x00AD, 0x00AD, "soft hyphen"),
    _Span(0x00B7, 0x00B7, "middle dot"),
    _Span(0x00D7, 0x00D7, "multiplication sign"),
    _Span(0x1680, 0x1680, "space"),
    _Span(0x180E, 0x180E, "invisible character"),
    _Span(0x2000, 0x200A, "space"),
    _Span(0x200B, 0x200F, "invisible character"),
    _Span(0x2012, 0x2015, "dash"),
    _Span(0x2018, 0x201F, "curly quote"),
    _Span(0x2022, 0x2023, "bullet"),
    _Span(0x2026, 0x2027, "ellipsis or hyphenation point"),
    _Span(0x2028, 0x202F, "line separator, bidi control or space"),
    _Span(0x2043, 0x2043, "hyphen bullet"),
    _Span(0x204C, 0x204D, "black leftwards or rightwards bullet"),
    _Span(0x205F, 0x2064, "space or invisible operator"),
    _Span(0x2190, 0x21FF, "arrow"),
    _Span(0x2219, 0x2219, "bullet operator"),
    _Span(0x2260, 0x2260, "not-equal sign"),
    _Span(0x2264, 0x2265, "less-or-equal or greater-or-equal sign"),
    _Span(0x22C5, 0x22C5, "dot operator"),
    _Span(0x25AA, 0x25AB, "small square used as a bullet"),
    _Span(0x25CB, 0x25CF, "circle used as a bullet"),
    _Span(0x25E6, 0x25E6, "white bullet"),
    _Span(0x2794, 0x27BF, "dingbat arrow", name_has="ARROW"),
    _Span(0x27F0, 0x27FF, "long arrow"),
    _Span(0x2900, 0x297F, "arrow"),
    _Span(0x2B00, 0x2BFF, "symbol arrow", name_has="ARROW"),
    _Span(0x3000, 0x3000, "space"),
    _Span(0xFEFF, 0xFEFF, "byte order mark"),
    _Span(0x1F800, 0x1F8FF, "supplemental arrow"),
)


class Finding(NamedTuple):
    """One character that does not belong in a keyboard-only file."""

    path: str
    line: int
    column: int
    char: str
    kind: str

    def __str__(self) -> str:
        """Name the file, the line, the column and the character, for a failure message."""
        name = unicodedata.name(self.char, "unnamed character")
        return f"{self.path}:{self.line}:{self.column}: U+{ord(self.char):04X} {name} ({self.kind})"


def kind_of(char: str) -> str | None:
    """Return what a character is when a keyboard has a plain replacement for it.

    Args:
        char: A single character.

    Returns:
        The family of the character, or ``None`` when it is allowed.

    """
    code = ord(char)
    name = unicodedata.name(char, "")
    for span in FORBIDDEN:
        if span.first <= code <= span.last and span.name_has in name:
            return span.kind
    return "bullet" if "BULLET" in name else None


def findings_in(path: str, text: str) -> list[Finding]:
    """Find every character of the forbidden class in a text.

    Lines are split on ``\\n`` only, so a separator character inside a line does not shift the
    line numbers a reader sees in an editor.

    Args:
        path: The name to report the text under.
        text: The text to scan.

    Returns:
        One finding per offending character, in reading order.

    """
    found: list[Finding] = []
    for number, line in enumerate(text.split("\n"), start=1):
        for column, char in enumerate(line, start=1):
            kind = kind_of(char)
            if kind is not None:
                found.append(Finding(path, number, column, char, kind))
    return found


def scan(root: Path) -> list[Finding]:
    """Scan the files of :data:`KEYBOARD_FILES` under a root.

    The files are decoded as plain UTF-8, so a byte order mark is read as a character and
    reported rather than swallowed.

    Args:
        root: The directory that holds the files.

    Returns:
        Every finding of every file, in file and reading order.

    """
    found: list[Finding] = []
    for name in KEYBOARD_FILES:
        found.extend(findings_in(name, (root / name).read_text(encoding="utf-8")))
    return found


def test_the_check_covers_the_readme_contributing_and_security_and_nothing_else() -> None:
    """The scanned set is exactly the three root files, and all exist."""
    assert KEYBOARD_FILES == ("README.md", "CONTRIBUTING.md", "SECURITY.md")
    for name in KEYBOARD_FILES:
        assert (REPO_ROOT / name).is_file(), f"{name} is not at the repository root"


def test_the_three_files_hold_only_keyboard_characters() -> None:
    """No file holds a dash, curly quote, ellipsis, arrow, bullet, middot or hidden space."""
    found = scan(REPO_ROOT)
    assert not found, "characters a keyboard does not type:\n" + "\n".join(map(str, found))


@pytest.mark.parametrize(
    ("code_point", "kind"),
    [
        (0x2014, "dash"),
        (0x2013, "dash"),
        (0x2018, "curly quote"),
        (0x2019, "curly quote"),
        (0x201C, "curly quote"),
        (0x201D, "curly quote"),
        (0x2026, "ellipsis or hyphenation point"),
        (0x2192, "arrow"),
        (0x2190, "arrow"),
        (0x21D2, "arrow"),
        (0x2022, "bullet"),
        (0x00B7, "middle dot"),
        (0x00A0, "non-breaking space"),
        (0x202F, "line separator, bidi control or space"),
        (0x2009, "space"),
        (0x200B, "invisible character"),
        (0x2060, "space or invisible operator"),
        (0xFEFF, "byte order mark"),
        (0x00AD, "soft hyphen"),
        (0x00D7, "multiplication sign"),
        (0x2260, "not-equal sign"),
        (0x2264, "less-or-equal or greater-or-equal sign"),
        (0x2265, "less-or-equal or greater-or-equal sign"),
        # Arrows: the dingbat, long, supplemental and symbol blocks.
        (0x27A1, "dingbat arrow"),
        (0x279C, "dingbat arrow"),
        (0x2794, "dingbat arrow"),
        (0x27BE, "dingbat arrow"),
        (0x27F6, "long arrow"),
        (0x27F0, "long arrow"),
        (0x27FF, "long arrow"),
        (0x2933, "arrow"),
        (0x297F, "arrow"),
        (0x2B05, "symbol arrow"),
        (0x2B95, "symbol arrow"),
        (0x2B06, "symbol arrow"),
        (0x1F800, "supplemental arrow"),
        # Bullet-like marks.
        (0x25E6, "white bullet"),
        (0x204C, "black leftwards or rightwards bullet"),
        (0x204D, "black leftwards or rightwards bullet"),
        (0x2023, "bullet"),
        (0x2043, "hyphen bullet"),
        (0x2219, "bullet operator"),
        (0x25AA, "small square used as a bullet"),
        (0x25AB, "small square used as a bullet"),
        (0x25CB, "circle used as a bullet"),
        (0x25CF, "circle used as a bullet"),
        (0x22C5, "dot operator"),
        # Named BULLET, outside the explicit ranges above.
        (0x25D8, "bullet"),
        (0x2619, "bullet"),
        (0x2765, "bullet"),
        (0x2767, "bullet"),
        (0x29BE, "bullet"),
        (0x29BF, "bullet"),
    ],
)
def test_every_character_of_the_class_is_found_with_file_line_and_character(
    code_point: int, kind: str
) -> None:
    """A planted character is reported under its file, line and column, with its code point."""
    planted = chr(code_point)
    text = f"first line\nsecond {planted}line\n"
    found = findings_in("README.md", text)
    assert found == [Finding("README.md", 2, 8, planted, kind)]
    message = str(found[0])
    assert message.startswith("README.md:2:8: ")
    assert f"U+{code_point:04X}" in message


def test_a_character_planted_in_a_copy_of_the_files_fails_the_scan(tmp_path: Path) -> None:
    """The scan of a root names the file and line of a planted character and only that."""
    for name in KEYBOARD_FILES:
        (tmp_path / name).write_text((REPO_ROOT / name).read_text(encoding="utf-8"), "utf-8")
    assert scan(tmp_path) == []

    contributing = tmp_path / "CONTRIBUTING.md"
    lines = contributing.read_text(encoding="utf-8").split("\n")
    lines[4] = lines[4] + " \u2014 planted"
    contributing.write_text("\n".join(lines), encoding="utf-8")

    found = scan(tmp_path)
    assert [(item.path, item.line, item.char) for item in found] == [
        ("CONTRIBUTING.md", 5, "\u2014")
    ]
    assert "CONTRIBUTING.md:5:" in str(found[0])
    assert "EM DASH" in str(found[0])


def test_a_character_planted_in_the_security_policy_fails_the_scan(tmp_path: Path) -> None:
    """The security policy is scanned like the other two: its file, line and character are named."""
    for name in KEYBOARD_FILES:
        (tmp_path / name).write_text((REPO_ROOT / name).read_text(encoding="utf-8"), "utf-8")
    assert scan(tmp_path) == []

    policy = tmp_path / "SECURITY.md"
    lines = policy.read_text(encoding="utf-8").split("\n")
    lines[2] = lines[2] + " \u2014 planted"
    policy.write_text("\n".join(lines), encoding="utf-8")

    found = scan(tmp_path)
    assert [(item.path, item.line, item.char) for item in found] == [("SECURITY.md", 3, "\u2014")]
    assert "SECURITY.md:3:" in str(found[0])
    assert "EM DASH" in str(found[0])


def test_a_byte_order_mark_at_the_start_of_a_file_is_reported(tmp_path: Path) -> None:
    """A BOM is read as a character, not swallowed by the decoder."""
    (tmp_path / "README.md").write_bytes(b"\xef\xbb\xbf# Title\n")
    (tmp_path / "CONTRIBUTING.md").write_text("# Contributing\n", encoding="utf-8")
    (tmp_path / "SECURITY.md").write_text("# Security Policy\n", encoding="utf-8")
    found = scan(tmp_path)
    assert [(item.path, item.line, item.column) for item in found] == [("README.md", 1, 1)]


def test_a_separator_inside_a_line_does_not_shift_the_line_numbers() -> None:
    """Only a line feed ends a line, so the numbers match what an editor shows."""
    text = "one\u2028still line one\ntwo \u2026\n"
    found = findings_in("README.md", text)
    assert [(item.line, item.column) for item in found] == [(1, 4), (2, 5)]


def test_plain_ascii_prose_and_code_pass() -> None:
    """Ordinary prose, hyphens, straight quotes, three dots and ``->`` are all allowed."""
    text = (
        'Use a hyphen - or a colon: it\'s "fine"...\n'
        "feature/* -> release/vX.Y.Z -> main, at most 50 chars, 2 x 3, >= 90%\n"
        "- a list marker\n* another\n"
    )
    assert findings_in("CONTRIBUTING.md", text) == []


@pytest.mark.parametrize(
    "code_point",
    [
        0x2261,  # identical to: exact meaning, no ASCII spelling
        0x2262,
        0x2263,
        0x2248,  # almost equal to
        0x2795,  # heavy plus sign: a dingbat, not an arrow
        0x2796,
        0x2797,
        0x27B0,  # curly loop
        0x2B1B,  # black large square: a symbol, not an arrow
        0x25A0,  # black square: not a bullet mark of the class
        0x25B6,  # black right-pointing triangle
        0x25C6,  # black diamond
        0x2B7E,  # horizontal tabulation key
        0x2B7F,  # vertical tabulation key
        0x2B90,  # return left
        0x2B91,  # return right
        0x2B92,  # newline left
        0x2B93,  # newline right
    ],
)
def test_signs_with_an_exact_meaning_and_non_arrows_of_mixed_blocks_are_allowed(
    code_point: int,
) -> None:
    """The class does not reach the mathematical signs and the symbols that are not arrows."""
    assert findings_in("README.md", f"text {chr(code_point)} text\n") == []


def test_every_character_named_bullet_is_flagged() -> None:
    """No character with BULLET in its Unicode name, in any block, gets past the scanner."""
    named = [
        char
        for char in map(chr, range(sys.maxunicode + 1))
        if "BULLET" in unicodedata.name(char, "")
    ]
    assert {0x2022, 0x25D8, 0x2619, 0x2765, 0x2767, 0x29BE, 0x29BF} <= set(map(ord, named))
    assert [char for char in named if kind_of(char) is None] == []
