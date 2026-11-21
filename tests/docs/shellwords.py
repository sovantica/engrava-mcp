"""The shell grammar the documentation census accepts for a command line.

A documented command is one line of a ``bash`` fence, or an inline code span used as a
command. Only a sequence of literal words is accepted, so that splitting the line with
:func:`shlex.split` gives exactly the argument vector bash would run. Everything bash would
interpret (operators, expansions, globs, a leading tilde, braces, an assignment prefix, a
reserved word, a line continuation) is refused with a reason, because the tests that run
a command run its argument vector and would otherwise run something else than the reader
types.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

#: Characters a word may hold outside quotes. ``#`` is allowed too, except at the start of a word.
_PLAIN_WORD_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./:=@%+,-"
)

#: Words that start a compound command or change how bash reads the line.
RESERVED_WORDS = frozenset(
    {
        "!",
        "[[",
        "]]",
        "{",
        "}",
        "case",
        "do",
        "done",
        "elif",
        "else",
        "esac",
        "fi",
        "for",
        "function",
        "if",
        "in",
        "select",
        "then",
        "time",
        "until",
        "while",
        "coproc",
    },
)

_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")

#: The platform annotation that marks a PowerShell command.
WINDOWS_ANNOTATION = "Windows"

#: The characters bash treats as blanks between words and before a comment (not Unicode spaces).
BLANKS = " \t"


@dataclass(frozen=True)
class CommandLine:
    """One documented command with its trailing comment.

    Attributes:
        raw: The line with its trailing comment and trailing whitespace removed.
        annotation: The trailing comment text, or an empty string when there is none.
        argv: The argument vector bash would run; ``None`` for a PowerShell line.

    """

    raw: str
    annotation: str
    argv: tuple[str, ...] | None

    @property
    def is_powershell(self) -> bool:
        """Whether the line is a PowerShell command (annotation ``Windows``)."""
        return self.argv is None


def split_comment(line: str) -> tuple[str, str | None]:
    """Split a trailing comment off a line the way bash reads it.

    A comment starts at an unquoted ``#`` that opens the line or follows unquoted whitespace.
    Single quotes, double quotes and backslashes are tracked, so ``engrava-mcp#typo`` is one
    word.

    Args:
        line: One raw line.

    Returns:
        The line without its comment and trailing whitespace, and the comment text with its
        marker and surrounding whitespace removed (``None`` when the line has no comment).

    """
    quote = ""
    escaped = False
    after_blank = True
    for position, char in enumerate(line):
        if escaped:
            escaped = False
            after_blank = False
            continue
        if quote:
            if char == quote:
                quote = ""
            elif char == "\\" and quote == '"':
                escaped = True
            after_blank = False
            continue
        if char == "\\":
            escaped = True
        elif char in "'\"":
            quote = char
        elif char == "#" and after_blank:
            return line[:position].rstrip(BLANKS), line[position + 1 :].strip(BLANKS)
        after_blank = char in BLANKS
    return line.rstrip(BLANKS), None


def _quoted_reason(char: str, quote: str) -> str | None:
    """Say why a character inside quotes is refused.

    ``$`` and a backtick are refused in both kinds of quote, and a backslash in double quotes:
    inside quotes any other character is a literal one.
    """
    if char in "$`":
        return f"an expansion ({char!r}) inside quotes"
    if quote == '"' and char == "\\":
        return "a backslash inside double quotes"
    return None


def _scan_reason(command: str) -> str | None:
    """Walk a command text and refuse what bash would interpret outside quotes."""
    quote = ""
    word_start = True
    for char in command:
        if quote:
            reason = _quoted_reason(char, quote)
            if reason is not None:
                return reason
            quote = "" if char == quote else quote
            word_start = False
        elif char in BLANKS:
            word_start = True
        elif char in "'\"":
            quote = char
            word_start = False
        elif char == "#" and word_start:
            return "a comment marker in the middle of the line"
        elif char != "#" and char not in _PLAIN_WORD_CHARS:
            return f"the character {char!r} outside quotes (operator, expansion, glob or escape)"
        else:
            word_start = False
    return "an unterminated quote" if quote else None


def refusal_reason(command: str) -> str | None:
    """Say why a command text (without its comment) is outside the supported grammar.

    Args:
        command: The command text with its trailing comment removed.

    Returns:
        The reason, or ``None`` when the text is a sequence of literal words.

    """
    if command.endswith("\\"):
        return "a line continuation (a trailing backslash)"
    reason = _scan_reason(command)
    if reason is not None:
        return reason
    try:
        words = shlex.split(command, comments=False, posix=True)
    except ValueError as error:
        return f"a line shlex cannot split ({error})"
    return _first_word_reason(command, words)


def _first_word_reason(command: str, words: list[str]) -> str | None:
    """Refuse an assignment prefix or an unquoted reserved word in first position."""
    if not words:
        return "an empty command"
    first_source = re.split("[ \t]+", command.lstrip(BLANKS), maxsplit=1)[0]
    if _ASSIGNMENT.match(first_source):
        return "an assignment prefix (bash would set a variable)"
    if first_source in RESERVED_WORDS:
        return f"the shell reserved word {first_source!r}"
    return None


def parse_command_line(raw_line: str) -> CommandLine | str | None:
    """Parse one line of a ``bash`` fence.

    Args:
        raw_line: The line as written in the document.

    Returns:
        ``None`` for a blank line or a line that holds only a comment, a refusal reason
        (``str``) when the line is outside the supported grammar, otherwise the parsed command.

    """
    if raw_line.rstrip(BLANKS).endswith("\\"):
        return "a line continuation (a trailing backslash)"
    command, comment = split_comment(raw_line)
    if not command:
        return None
    annotation = comment or ""
    if annotation == WINDOWS_ANNOTATION:
        return CommandLine(raw=command, annotation=annotation, argv=None)
    reason = refusal_reason(command)
    if reason is not None:
        return reason
    return CommandLine(
        raw=command,
        annotation=annotation,
        argv=tuple(shlex.split(command, comments=False, posix=True)),
    )


def parse_span_command(text: str) -> tuple[str, ...] | str:
    """Parse an inline code span that is used as a command.

    Args:
        text: The span text.

    Returns:
        The argument vector, or the reason the span is outside the supported grammar.

    """
    reason = refusal_reason(text.strip(BLANKS))
    if reason is not None:
        return reason
    return tuple(shlex.split(text, comments=False, posix=True))
