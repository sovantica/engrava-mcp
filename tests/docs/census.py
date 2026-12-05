"""Discover every example in a Markdown document, independently of any registry.

The census reads a document with a Markdown parser and yields four kinds of item:

``fence``
    a fenced code block, with its language and text;
``command``
    one logical line of a ``bash`` fence;
``span``
    an inline code span, wherever it stands (headings and table cells included);
``prose``
    a block of text (heading, paragraph, table cell, HTML block or inline HTML), with its
    code spans written as backtick text.

Every item has a structural key. The key says where the item stands (file, section, block,
table cell, span or command ordinal) and not what it says, so a new occurrence of an approved
text is a new key. The parser's token types form a closed list: an indented code block, a block
quote, a thematic break, a link reference definition or a footnote definition is refused with a
diagnostic instead of being walked past, so an example cannot be added in a form the census does
not see.

This module knows nothing of the registry; see :mod:`tests.docs.registry`.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

from tests.docs.shellwords import BLANKS, CommandLine, parse_command_line, split_comment

if TYPE_CHECKING:
    from collections.abc import Iterator

    from markdown_it.token import Token

#: Item kinds, in the order the census reports them.
KINDS = ("fence", "command", "span", "prose")

#: The inline node types the census knows how to read.
_KNOWN_INLINE = frozenset(
    {
        "text",
        "code_inline",
        "em",
        "strong",
        "link",
        "image",
        "softbreak",
        "hardbreak",
        "html_inline",
        "text_special",
    },
)

#: The block node types that hold text and are walked.
_LEAF_BLOCKS = frozenset({"paragraph", "fence", "html_block", "table"})
_LIST_BLOCKS = frozenset({"bullet_list", "ordered_list"})

#: A raw line that starts a link reference definition or a footnote definition.
_DEFINITION = re.compile(r"^ {0,3}\[[^\]]+\]:")

#: The fence language whose lines are commands.
BASH = "bash"


@dataclass(frozen=True)
class Item:
    """One thing the census found in a document.

    Attributes:
        kind: One of :data:`KINDS`.
        key: The structural key (see :func:`make_key`).
        text: The text the digest covers (for a fence, the language line and the body).
        line: The 1-based line of the item in its document (informative, never an identity).
        language: The fence language (``fence`` items), else an empty string.
        command: The parsed command (``command`` items), else ``None``.
        lead: The standalone comments that label a command (``command`` items): the comment lines
            of the nearest run above it in its fence, with their markers removed.

    """

    kind: str
    key: str
    text: str
    line: int
    language: str = ""
    command: CommandLine | None = None
    lead: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        """The SHA-256 of :attr:`text`."""
        return digest_of(self.text)


@dataclass(frozen=True)
class Refusal:
    """A construct the census refuses to walk past."""

    key: str
    message: str


@dataclass
class Discovery:
    """The result of reading one document."""

    name: str
    items: list[Item] = field(default_factory=list)
    refusals: list[Refusal] = field(default_factory=list)

    def by_key(self) -> dict[str, Item]:
        """Map every key to its item (a key found twice keeps the first)."""
        mapping: dict[str, Item] = {}
        for item in self.items:
            mapping.setdefault(item.key, item)
        return mapping

    def of_kind(self, kind: str) -> list[Item]:
        """Return the items of one kind in document order."""
        return [item for item in self.items if item.kind == kind]


def digest_of(text: str) -> str:
    """Return the SHA-256 (hex) of a text.

    Args:
        text: The item text.

    Returns:
        The lowercase hexadecimal digest of its UTF-8 encoding.

    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_key(kind: str, name: str, section: tuple[int, ...], where: str) -> str:
    """Build a structural key.

    Args:
        kind: The item kind.
        name: The document name (``README.md``).
        section: The ordinal path of headings; empty for the text before the first heading.
        where: The location inside the section (``heading`` or ``body/b3/r2c1/k1`` and the like).

    Returns:
        The key ``kind|name|section|where``, with ``-`` for the document-root section.

    """
    path = ".".join(str(part) for part in section) if section else "-"
    return f"{kind}|{name}|{path}|{where}"


def normalize_space(text: str) -> str:
    """Collapse every run of whitespace to one space, so a rewrap changes no digest."""
    return " ".join(text.split())


def _backtick_text(content: str) -> str:
    """Write a code span's content as backtick text."""
    longest = max((len(run) for run in re.findall(r"`+", content)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if content.startswith("`") or content.endswith("`") else ""
    return f"{fence}{pad}{content}{pad}{fence}"


def _destination(target: object, title: object) -> str:
    """Write a link or image destination with its title, which a reader sees as a tooltip."""
    return f'{target} "{title}"' if title else str(target)


#: The characters that begin a token of the text the digest covers: a link or image, a code span,
#: emphasis, raw HTML, and the backslash that escapes them. Literal text writes each after a
#: backslash, so text and markup never produce the same characters.
_STRUCTURAL = re.compile(r"([\\\[`*_<])")


def _literal(text: str) -> str:
    """Write literal text so that it cannot be read as a link, a code span, emphasis or HTML."""
    return _STRUCTURAL.sub(r"\\\1", text)


def render_inline(node: SyntaxTreeNode) -> str:
    """Write the inline children of a node as Markdown-like text, code spans in backticks.

    Args:
        node: An ``inline`` node.

    Returns:
        The text, with whitespace collapsed. Link targets, image sources and their titles are
        written out, so a changed target or title changes the text.

    """
    parts: list[str] = []
    for child in node.children:
        kind = child.type
        if kind == "code_inline":
            parts.append(_backtick_text(child.content))
        elif kind in {"softbreak", "hardbreak"}:
            parts.append("\n")
        elif kind == "link":
            target = _destination(child.attrs.get("href", ""), child.attrs.get("title", ""))
            parts.append(f"[{render_inline(child)}]({target})")
        elif kind == "image":
            target = _destination(child.attrs.get("src", ""), child.attrs.get("title", ""))
            parts.append(f"![{child.content}]({target})")
        elif kind in {"em", "strong"}:
            marker = child.nester_tokens.opening.markup if child.nester_tokens else ""
            parts.append(f"{marker}{render_inline(child)}{marker}")
        elif kind == "html_inline":
            parts.append(child.content)
        else:
            parts.append(_literal(child.content))
    return normalize_space("".join(parts))


def split_table_row(line: str) -> list[str]:
    """Split a raw table row into cells with the table parser's own rules.

    A pipe separates cells unless the character right before it is a backslash (the parser
    tests only that one character, not an odd run of backslashes), whatever the pipe stands in,
    so a pipe inside a code span splits the cell too. One empty cell before the first pipe and
    one after the last are the row's outer delimiters and are dropped.

    Args:
        line: The raw row.

    Returns:
        The cell texts, in order.

    """
    text = line.strip()
    cells: list[str] = []
    start = 0
    escaped = False
    for position, char in enumerate(text):
        if char == "|" and not escaped:
            cells.append(text[start:position])
            start = position + 1
        escaped = char == "\\"
    cells.append(text[start:])
    if cells and cells[0] == "":
        cells.pop(0)
    if cells and cells[-1] == "":
        cells.pop()
    return cells


#: How deep the parser nests blocks before it stops reading them as blocks. Its default is 20,
#: which ten levels of list reach: everything below the limit is then read as paragraph text, and a
#: fence there is not a fence to the census. The limit is raised well above any real document, and
#: a document that comes within two levels of it is refused (see :func:`discover`).
MAX_NESTING = 100


def _parser() -> MarkdownIt:
    """Build the CommonMark parser with tables and HTML enabled."""
    parser = MarkdownIt("commonmark", {"html": True, "maxNesting": MAX_NESTING}).enable("table")
    # Keep the entities and escapes the parser reads as text_special tokens, so the source they
    # stand for can be told from a literal that merely looks the same (see ``_special_markups``).
    return parser.disable("text_join")


class _Walker:
    """Walk one parsed document and collect its items and refusals."""

    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self.lines = text.split("\n")
        self.discovery = Discovery(name)
        self.section: tuple[int, ...] = ()
        self.block = 0
        self._stack: list[tuple[int, tuple[int, ...]]] = []
        self._children: dict[tuple[int, ...], int] = {}

    # ----- helpers -------------------------------------------------------------------------

    def _key(self, kind: str, where: str) -> str:
        return make_key(kind, self.name, self.section, where)

    def _add(self, item: Item) -> None:
        self.discovery.items.append(item)

    def _refuse(self, kind: str, where: str, message: str) -> None:
        self.discovery.refusals.append(Refusal(self._key(kind, where), message))

    @staticmethod
    def _line(node: SyntaxTreeNode) -> int:
        return (node.map[0] + 1) if node.map else 0

    # ----- sections ------------------------------------------------------------------------

    def _open_section(self, level: int) -> None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        parent = self._stack[-1][1] if self._stack else ()
        ordinal = self._children.get(parent, 0) + 1
        self._children[parent] = ordinal
        self.section = (*parent, ordinal)
        self._stack.append((level, self.section))
        self.block = 0

    # ----- walking -------------------------------------------------------------------------

    def run(self, root: SyntaxTreeNode) -> Discovery:
        """Walk the document root."""
        for node in root.children:
            if node.type == "heading":
                self._open_section(int(node.tag[1:]))
                self._inline_container(node.children[0], "heading", self._line(node))
            elif node.type in _LIST_BLOCKS:
                for item in node.children:
                    self.block += 1
                    self._list_item(item, f"b{self.block}")
            else:
                self.block += 1
                self._block(node, f"b{self.block}")
        return self.discovery

    def _list_item(self, node: SyntaxTreeNode, path: str) -> None:
        """Record a list item as a prose item of its own, then walk its children.

        A list item holds no inline text of its own: its text is in the paragraphs inside it, which
        are separate items. Its digest input is therefore its own text, the empty string, and what
        the item adds is its key, so an item added to a list, or an empty one, is an item of the
        census without an entry.
        """
        self._add(Item("prose", self._key("prose", f"body/{path}"), "", self._line(node)))
        ordinal = 0
        for child in node.children:
            if child.type in _LIST_BLOCKS:
                for nested in child.children:
                    ordinal += 1
                    self._list_item(nested, f"{path}.{ordinal}")
            else:
                ordinal += 1
                self._block(child, f"{path}.{ordinal}")

    def _block(self, node: SyntaxTreeNode, path: str) -> None:
        where = f"body/{path}"
        kind = node.type
        if kind == "paragraph":
            self._inline_container(node.children[0], where, self._line(node))
        elif kind == "heading":
            # A heading inside a list item (``- ### Run it``) is text of the item, not a section.
            self._inline_container(node.children[0], where, self._line(node))
        elif kind == "fence":
            self._fence(node, where)
        elif kind == "html_block":
            self._add(Item("prose", self._key("prose", where), node.content, self._line(node)))
        elif kind == "table":
            self._table(node, where)
        elif kind == "code_block":
            self._refuse(
                "block",
                where,
                "an indented code block: write the example as a fenced block with a language",
            )
        else:
            self._refuse("block", where, f"a {kind!r} block, which the census does not read")

    def _fence(self, node: SyntaxTreeNode, where: str) -> None:
        language = node.info.strip()
        line = self._line(node)
        self._add(
            Item(
                "fence",
                self._key("fence", where),
                f"{language}\n{node.content}",
                line,
                language=language,
            ),
        )
        if language != BASH:
            return
        ordinal = 0
        lead: list[str] = []
        after_command = False
        for offset, raw in enumerate(node.content.split("\n")):
            parsed = parse_command_line(raw)
            if parsed is None:
                if raw.strip(BLANKS):
                    # A comment-only line labels the commands below it, up to the next such run.
                    if after_command:
                        lead, after_command = [], False
                    lead.append(split_comment(raw)[1] or "")
                continue
            after_command = True
            ordinal += 1
            key = self._key("command", f"{where}/L{ordinal}")
            if isinstance(parsed, str):
                self.discovery.refusals.append(
                    Refusal(key, f"a command the census refuses: {parsed}: {raw.strip()!r}"),
                )
                continue
            self._add(
                Item(
                    "command",
                    key,
                    raw.rstrip(BLANKS),
                    line + 1 + offset,
                    language=language,
                    command=parsed,
                    lead=tuple(lead),
                ),
            )

    def _table(self, node: SyntaxTreeNode, where: str) -> None:
        rows = [row for part in node.children for row in part.children]
        width = len(rows[0].children) if rows else 0
        for row_number, row in enumerate(rows, start=1):
            if row.map is not None and row_number > 1:
                raw = self.lines[row.map[0]]
                cells = split_table_row(raw)
                if len(cells) > width:
                    self._refuse(
                        "block",
                        f"{where}/r{row_number}",
                        f"a table row with {len(cells)} cells under a header of {width}: "
                        f"{raw.strip()!r} (a renderer shows every cell, the parser drops the rest)",
                    )
            for column, cell in enumerate(row.children, start=1):
                self._inline_container(
                    cell.children[0],
                    f"{where}/r{row_number}c{column}",
                    self._line(row) or self._line(node),
                )

    def _inline_container(self, inline: SyntaxTreeNode, where: str, line: int) -> None:
        """Record the prose of an inline container and the spans and inline HTML inside it."""
        for child in _walk_inline(inline):
            if child.type not in _KNOWN_INLINE:
                self._refuse(
                    "prose", where, f"an inline {child.type!r}, which the census does not read"
                )
        text = render_inline(inline)
        self._add(Item("prose", self._key("prose", where), text, line))
        spans = 0
        htmls = 0
        for child in _walk_inline(inline):
            if child.type == "code_inline":
                spans += 1
                self._add(Item("span", self._key("span", f"{where}/k{spans}"), child.content, line))
            elif child.type == "html_inline":
                htmls += 1
                self._add(
                    Item("prose", self._key("prose", f"{where}/h{htmls}"), child.content, line),
                )


def _walk_inline(node: SyntaxTreeNode) -> Iterator[SyntaxTreeNode]:
    """Yield the inline descendants of an inline node in document order."""
    for child in node.children:
        yield child
        yield from _walk_inline(child)


_WORD = re.compile(r"[A-Za-z0-9]+")
_LIST_MARKER = re.compile(r"^[ \t>]*(?:[-*+]|\d+[.)])[ \t]+", re.MULTILINE)


def _special_markups(tokens: list[Token]) -> list[str]:
    """The source text of every entity and backslash escape the parser read as text.

    The parser keeps each as a ``text_special`` token whose ``markup`` is the source and whose
    content is what it stands for (``&amp;`` is ``&``), so the words of that source are not words
    of the text. A look-alike in a code span, a URL or a fence is not such a token and stays.
    """
    return [
        child.markup
        for token in tokens
        for child in token.children or []
        if child.type == "text_special"
    ]


def _unrepresented_words(text: str, items: list[Item], specials: list[str]) -> list[str]:
    """List the words the source holds more often than the items of the document do.

    The parser silently drops some of what a reader sees (a link title was one); this is the check
    that the census would notice. The words of the source, list markers and the source of the
    entities and escapes the parser decoded aside, are counted and compared with the words of
    every prose and fence item, so a word that the items hold fewer times than the source is text
    the census did not read.
    """
    source_text = _LIST_MARKER.sub("", text)
    for markup in specials:
        source_text = source_text.replace(markup, " ", 1)
    source = Counter(word.lower() for word in _WORD.findall(source_text))
    held: Counter[str] = Counter()
    for item in items:
        if item.kind in {"prose", "fence"}:
            held.update(word.lower() for word in _WORD.findall(item.text))
    return sorted(word for word, count in source.items() if count > held[word])


def discover(name: str, text: str) -> Discovery:
    """Read a document and return its items and refusals.

    Args:
        name: The document's name, the first part of every key (``README.md``).
        text: The document text.

    Returns:
        Every item in document order and every refusal.

    """
    text = text.replace("\r\n", "\n")
    parser = _parser()
    env: dict[str, object] = {}
    tokens = parser.parse(text, env)
    walker = _Walker(name, text)
    discovery = walker.run(SyntaxTreeNode(tokens))
    # A construct the census already refuses accounts for the text it holds, so it is not reported
    # a second time as text no item holds.
    unrepresented = (
        []
        if discovery.refusals
        else _unrepresented_words(text, discovery.items, _special_markups(tokens))
    )
    if unrepresented:
        discovery.refusals.append(
            Refusal(
                make_key("block", name, (), "coverage"),
                "text of the document that no item holds, so the census cannot see it: "
                f"{unrepresented[:10]}",
            ),
        )
    deepest = max(tokens, key=lambda token: token.level, default=None)
    if deepest is not None and deepest.level >= MAX_NESTING - 2:
        line = deepest.map[0] + 1 if deepest.map else 0
        discovery.refusals.append(
            Refusal(
                make_key("block", name, (), "nesting"),
                f"blocks nested to the parser's limit of {MAX_NESTING} levels near line {line}: "
                "what lies below it is read as text, so the census cannot see it",
            ),
        )
    fenced: set[int] = set()
    for token in tokens:
        if token.type == "fence" and token.map:
            fenced.update(range(token.map[0], token.map[1]))
    for number, line in enumerate(text.split("\n")):
        if number not in fenced and _DEFINITION.match(line):
            discovery.refusals.append(
                Refusal(
                    make_key("block", name, (), f"line{number + 1}"),
                    f"a link reference or footnote definition: {line.strip()!r}",
                ),
            )
    if env.get("references"):
        discovery.refusals.append(
            Refusal(make_key("block", name, (), "references"), "the parser holds link references"),
        )
    return discovery
