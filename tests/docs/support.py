"""Helpers the documentation bindings share.

Every structured example a binding parses (a JSON block, a YAML fragment, the members of an
inline span) is parsed in full and compared with the members the registry approves, so a
documented member cannot be dropped, added or renamed unnoticed. Placeholders are the one thing
a binding replaces, and only after the placeholder text itself matched the approved one.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sqlite3
import sys
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import yaml
from engrava import open_store
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tests.docs import registry as _registry
from tests.docs.census import split_table_row
from tests.docs.harness import hermetic_env
from tests.docs.registry import (
    REPO_ROOT,
    Example,
    current_texts,
    example,
    repo_discoveries,
    repo_registry,
    resolve,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path
    from types import ModuleType

    import pytest

#: The tools the server registers only outside read-only mode, as the README lists them.
WRITE_TOOLS = frozenset(
    {
        "store_thought",
        "update_thought",
        "link_thoughts",
        "delete_thought",
        "delete_edge",
        "store_action",
        "update_action",
        "invalidate_thought",
        "invalidate_edge",
        "verify_journal",
    },
)

#: The tools every server registers.
READ_TOOLS = frozenset(
    {
        "get_thought",
        "search_memory",
        "search_keywords",
        "list_memory",
        "query_memory",
        "memory_stats",
        "get_edges",
        "list_edges",
        "get_actions",
    },
)

#: The members a client entry may carry; any other launch setting would be ignored by this harness.
CLIENT_ENTRY_MEMBERS = frozenset({"command", "args", "env", "type"})


#: The engrava extra each embedding extra of this package must add. It is written out here, not
#: read from ``pyproject.toml``, so a package whose extras were wired to each other's would not
#: satisfy the cases that check it against its own metadata.
ENGRAVA_EXTRA_OF = {
    "hf": "embeddings-hf",
    "openai": "embeddings-openai",
    "ollama": "embeddings-ollama",
}


def engrava_requirement(requirements: Sequence[str]) -> Requirement:
    """Find the requirement on engrava that applies to this interpreter among an extra's.

    The requirement is found by the canonical name of its distribution, so another dependency
    alongside it does not matter, and its marker is evaluated for the interpreter the cases run
    in (an extra's requirement disabled on every supported Python is not the one that installs).

    Raises:
        AssertionError: When not exactly one requirement on engrava applies.

    """
    applicable = [
        requirement
        for requirement in map(Requirement, requirements)
        if canonicalize_name(requirement.name) == "engrava"
        and (requirement.marker is None or requirement.marker.evaluate({"extra": ""}))
    ]
    assert len(applicable) == 1, (
        f"{len(applicable)} requirements on engrava apply in {requirements}"
    )
    return applicable[0]


def pyproject() -> dict[str, Any]:
    """Read ``pyproject.toml`` of the checkout."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def console_script() -> str:
    """The one console script name of ``[project.scripts]``."""
    scripts = pyproject()["project"]["scripts"]
    assert len(scripts) == 1, scripts
    return str(next(iter(scripts)))


def workflow(name: str) -> dict[str, Any]:
    """Read a workflow file; YAML 1.1 reads the key ``on`` as ``True``, so it is renamed."""
    path = REPO_ROOT / ".github" / "workflows" / name
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    if True in parsed:
        parsed["on"] = parsed.pop(True)
    assert isinstance(parsed, dict)
    return parsed


def require_library_import(text: str) -> str:
    """Require a text to be exactly ``import engrava``: one statement, one name, no alias.

    The install layer runs the documented import in a child interpreter, so every run of it
    goes through this check first.

    Raises:
        AssertionError: When the text is anything else.

    """
    body = ast.parse(text).body
    assert len(body) == 1, f"{text!r} is not one statement"
    statement = body[0]
    assert isinstance(statement, ast.Import), f"{text!r} is not an import statement"
    names = [(alias.name, alias.asname) for alias in statement.names]
    assert names == [("engrava", None)], f"{text!r} imports {names}"
    return text


def import_statement(found: Example) -> str:
    """Return the documented import after checking it is the approved ``import engrava``."""
    assert found.text == found.entry.approved, f"{found.entry.ref}: {found.text!r} is not approved"
    return require_library_import(found.text)


def use_documents(
    monkeypatch: pytest.MonkeyPatch,
    texts: Mapping[str, str],
    extra_entries: Sequence[Any] = (),
) -> None:
    """Make every documentation test read changed documents, for the rest of the test.

    The change is put in place as the active source of :mod:`tests.docs.registry`, which every
    test reads through, and it layers on a change already in place. See
    :func:`tests.docs.registry.with_documents` for what is refreshed and what is not.
    """
    monkeypatch.setattr(_registry, "ACTIVE_SOURCE", _registry.with_documents(texts, extra_entries))


def _row_of(name: str, cell_key: str) -> tuple[int, int, list[str]]:
    """The line number, column and source lines of the table row that holds a cell."""
    item = repo_discoveries()[name].by_key()[cell_key]
    column = int(re.search(r"c(\d+)$", cell_key)[1])  # type: ignore[index]
    return item.line, column, current_texts()[name].split("\n")


def with_cell(name: str, cell_key: str, content: str) -> str:
    """The text of a document with the content of one table cell replaced, found by its key."""
    line, column, lines = _row_of(name, cell_key)
    cells = split_table_row(lines[line - 1])
    cells[column - 1] = f" {content} "
    lines[line - 1] = "|" + "|".join(cells) + "|"
    return "\n".join(lines)


def with_fence_body(name: str, fence_key: str, body: str) -> str:
    """The text of a document with the body of one fenced block replaced, found by its key."""
    fence = repo_discoveries()[name].by_key()[fence_key]
    lines = current_texts()[name].split("\n")
    start = fence.line
    end = start
    while not lines[end].lstrip().startswith(("```", "~~~")):
        end += 1
    lines[start:end] = body.rstrip("\n").split("\n")
    return "\n".join(lines)


def with_words(name: str, item_key: str, old: str, new: str) -> str:
    """The text of a document with some words of one paragraph or heading replaced.

    The item is located by its key, and the words are matched whatever the paragraph's line
    breaks, so the change does not depend on how the paragraph is wrapped.

    Raises:
        ValueError: When the words are not in the item.

    """
    item = repo_discoveries()[name].by_key()[item_key]
    lines = current_texts()[name].split("\n")
    start = item.line - 1
    end = start
    while end < len(lines) and lines[end].strip():
        end += 1
    pattern = re.compile(r"\s+".join(re.escape(word) for word in old.split()))
    segment, count = pattern.subn(lambda _match: new, "\n".join(lines[start:end]), count=1)
    if count != 1:
        message = f"{old!r} is not in {item_key}"
        raise ValueError(message)
    lines[start:end] = segment.split("\n")
    return "\n".join(lines)


def assert_introduces(intro_ref: str, fence_ref: str) -> None:
    """Require the approved introduction of a block to be what the document says, right before it.

    The introduction is a paragraph or a heading that says which client, file or launch the block
    belongs to; its complete text is approved, so a sentence that reverses the relation fails, and
    it must be the block right before the fence, in the same section.
    """
    intro = example(intro_ref)
    assert intro.text == intro.entry.approved, (
        f"{intro_ref}: {intro.text!r} is not the approved text {intro.entry.approved!r}"
    )
    assert is_just_before(intro.item.key, example(fence_ref).item.key), (
        f"{intro_ref} must be the block right before {fence_ref}"
    )


def is_just_before(label_key: str, fence_key: str) -> bool:
    """Whether an item's block is the block right before a fence, in the same section."""
    _kind, name, section, where = label_key.split("|")
    _kind2, name2, section2, where2 = fence_key.split("|")
    if (name, section) != (name2, section2):
        return False
    fence_block = where2.split("/")[1]
    if where == "heading":
        return fence_block == "b1"
    label_block = where.split("/")[1]
    return int(fence_block.removeprefix("b")) == int(label_block.removeprefix("b")) + 1


def with_span(name: str, span_key: str, content: str) -> str:
    """The text of a document with the text of one code span of a paragraph replaced.

    The span is found by its key: its paragraph is located by the item's line, and among the
    paragraph's spans of the same text the one that has the span's ordinal is the one replaced,
    so the change does not depend on how the paragraph is wrapped or on the words around it.
    """
    discovery = repo_discoveries()[name]
    span = discovery.by_key()[span_key]
    stem, _, ordinal_text = span_key.rpartition("/k")
    block = discovery.by_key()["prose|" + stem.split("|", 1)[1]]
    lines = current_texts()[name].split("\n")
    start = block.line - 1
    end = start
    while end < len(lines) and lines[end].strip():
        end += 1
    segment = "\n".join(lines[start:end])
    earlier = sum(
        1
        for item in discovery.of_kind("span")
        if item.key.startswith(f"{stem}/k")
        and item.text == span.text
        and int(item.key.rpartition("/k")[2]) < int(ordinal_text)
    )
    needle = f"`{span.text}`"
    position = -1
    for _ in range(earlier + 1):
        position = segment.index(needle, position + 1)
    changed = segment[:position] + f"`{content}`" + segment[position + len(needle) :]
    lines[start:end] = changed.split("\n")
    return "\n".join(lines)


def with_row_after(name: str, cell_key: str, contents: Sequence[str]) -> str:
    """The text of a document with a table row added below the row that holds a cell."""
    line, _column, lines = _row_of(name, cell_key)
    lines.insert(line, "|" + "|".join(f" {content} " for content in contents) + "|")
    return "\n".join(lines)


def compatibility_rows() -> list[tuple[Example, Example]]:
    """The body rows of the README's compatibility table as the document is now.

    The rows are found by walking the census items of the section headed ``Compatibility``, not
    from a list of references, so a row added to the table is one of them. Each row gives the code
    span of its first cell (the version) and of its second (the engrava range), resolved through
    their registry entries.

    Raises:
        AssertionError: When the section or its one table is missing, a cell holds no code span,
            or a row's span has no registry entry.

    """
    discovery = repo_discoveries()["README.md"]
    headings = [
        item
        for item in discovery.of_kind("prose")
        if item.key.endswith("|heading") and item.text == "Compatibility"
    ]
    assert len(headings) == 1, f"README has {len(headings)} sections headed 'Compatibility'"
    section = re.escape(headings[0].key.split("|")[2])
    cell = re.compile(
        rf"^prose\|README\.md\|{section}\|(?P<where>body/b\d+/r(?P<row>\d+)c(?P<col>\d+))$"
    )
    tables: dict[str, dict[int, dict[int, str]]] = {}
    for item in discovery.of_kind("prose"):
        found = cell.match(item.key)
        if found is not None:
            block = found["where"].split("/r", 1)[0]
            tables.setdefault(block, {}).setdefault(int(found["row"]), {})[int(found["col"])] = (
                item.key
            )
    assert len(tables) == 1, f"the Compatibility section holds {len(tables)} tables, not one"
    by_key = {entry.key: entry for entry in repo_registry().entries}
    rows = []
    for number, cells in sorted(next(iter(tables.values())).items()):
        if number == 1:
            continue
        pair = []
        for column in (1, 2):
            span_key = f"{cells[column]}/k1".replace("prose|", "span|", 1)
            assert span_key in discovery.by_key(), f"row {number}, column {column} has no code span"
            assert span_key in by_key, f"row {number} of the compatibility table is not registered"
            pair.append(resolve(by_key[span_key]))
        rows.append((pair[0], pair[1]))
    assert rows, "the compatibility table has no body rows"
    return rows


def table_cell(ref: str, *, incidental: bool = False) -> tuple[str, str, str, int, int]:
    """Say where the item of a reference stands in a table: document, section, block, row, column.

    Args:
        ref: The reference.
        incidental: Whether the read only finds out where the item stands, to route another read.

    Raises:
        AssertionError: When the item is not inside a table cell.

    """
    _kind, name, section, where = example(ref, incidental=incidental).item.key.split("|")
    found = re.match(r"body/(?P<block>b[\d.]+)/r(?P<row>\d+)c(?P<column>\d+)", where)
    assert found is not None, f"{ref} does not stand in a table cell: {where}"
    return name, section, found["block"], int(found["row"]), int(found["column"])


def assert_same_row(*refs: str) -> None:
    """Require every item to stand in one row of one table."""
    rows = {table_cell(ref)[:4] for ref in refs}
    assert len(rows) == 1, f"{refs} do not stand in one table row: {rows}"


def migration_example(ref: str) -> Example:
    """Read an example of the migration table, after the ordered header pair has been validated.

    The table's first row must be the approved ``Before`` then ``After``, in its first two columns
    of one table, and the example must stand in that table, below the header, in one of the two
    columns. Every read of an example of the table goes through here, so a table whose headers are
    swapped, repeated or moved fails every case that uses an example, not only the one that checks
    the headers.

    Raises:
        AssertionError: When the headers are not that pair or the example is not in that table.

    """
    for header_ref, column, text in (("I11.h1", 1, "Before"), ("I11.h2", 2, "After")):
        header = example(header_ref)
        assert header.text == header.entry.approved == text, (
            f"the {header_ref} header is {header.text!r}, not {text!r}"
        )
        assert_column(column, header_ref)
    assert_same_row("I11.h1", "I11.h2")
    found = example(ref)
    name, section, block, row, column = table_cell(ref)
    assert (name, section, block) == table_cell("I11.h1")[:3], (
        f"{ref} is not in the migration table"
    )
    assert row > table_cell("I11.h1")[3], f"{ref} does not stand below the headers"
    assert column in {1, 2}, f"{ref} stands in column {column}, not Before or After"
    return found


def in_migration_table(ref: str) -> bool:
    """Whether an item is an example of the migration table: in its body, below the headers."""
    try:
        header = table_cell("I11.h1", incidental=True)
        name, section, block, row, _column = table_cell(ref, incidental=True)
    except AssertionError:
        return False
    return (name, section, block) == header[:3] and row > header[3]


def documented_example(ref: str) -> Example:
    """Read an example, through the header-validated accessor if it is in the migration table."""
    return migration_example(ref) if in_migration_table(ref) else example(ref)


def assert_same_cell(*refs: str) -> None:
    """Require every item to stand in one cell of one table."""
    cells = {table_cell(ref)[:5] for ref in refs}
    assert len(cells) == 1, f"{refs} do not stand in one table cell: {cells}"


def assert_same_block(*refs: str) -> None:
    """Require every item to stand in one block (one paragraph or list item) of one section."""
    blocks = set()
    for ref in refs:
        _kind, name, section, where = example(ref).item.key.split("|")
        blocks.add((name, section, "/".join(where.split("/")[:2])))
    assert len(blocks) == 1, f"{refs} do not stand in one block: {blocks}"


def assert_column(column: int, *refs: str) -> None:
    """Require every item to stand in one column of the same table."""
    cells = [table_cell(ref) for ref in refs]
    assert len({cell[:3] for cell in cells}) == 1, f"{refs} are not in one table"
    assert {cell[4] for cell in cells} == {column}, f"{refs} are not all in column {column}"


_SHELL_TOKEN = re.compile(
    r"""'(?P<single>[^']*)'"""
    r'''|"(?P<double>(?:\\.|[^"\\])*)"'''
    r"""|\\(?P<escaped>.)"""
    r"""|(?P<space>[ \t\n]+)"""
    r"""|(?P<plain>[^ \t\n'"\\]+)""",
    re.DOTALL,
)


def bash_words(text: str) -> list[tuple[str, bool]]:
    """Split one shell command into words, saying for each whether the shell expands it.

    Quotes and backslashes are read as bash reads them, and words are separated by the blanks bash
    separates them by (a space, a tab or a newline), so spacing and quoting that give the same
    arguments give the same words and any other character, a no-break space included, belongs to
    its word. A word expands when a ``$`` or a backtick stands in it outside
    single quotes and is not escaped, so ``"${RUNNER_TEMP}/x"`` expands and ``'${RUNNER_TEMP}/x'``
    is passed literally.

    Raises:
        AssertionError: When a quote or an escape is left open.

    """
    words: list[tuple[str, bool]] = []
    current = ""
    in_word = False
    expands = False
    position = 0
    for match in _SHELL_TOKEN.finditer(text):
        assert match.start() == position, f"an unterminated quote or escape in {text!r}"
        position = match.end()
        if match["space"] is not None:
            if in_word:
                words.append((current, expands))
                current, in_word, expands = "", False, False
            continue
        in_word = True
        if match["single"] is not None:
            current += match["single"]
        elif match["double"] is not None:
            current += re.sub(r'\\(["\\$`])', r"\1", match["double"])
            expands = expands or bool(re.search(r"[$`]", re.sub(r"\\.", "", match["double"])))
        elif match["escaped"] is not None:
            current += match["escaped"]
        else:
            current += match["plain"]
            expands = expands or bool(re.search(r"[$`]", match["plain"]))
    assert position == len(text), f"an unterminated quote or escape in {text!r}"
    if in_word:
        words.append((current, expands))
    return words


def load_checker() -> ModuleType:
    """Load ``scripts/check_docs_cases.py`` as a module."""
    script = REPO_ROOT / "scripts" / "check_docs_cases.py"
    spec = importlib.util.spec_from_file_location("check_docs_cases", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass of the script finds its module here
    spec.loader.exec_module(module)
    return module


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a key that appears twice."""
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            message = f"duplicate key {key!r} in a JSON object"
            raise ValueError(message)
        seen[key] = value
    return seen


def load_json(text: str) -> Any:  # noqa: ANN401
    """Parse documented JSON, refusing a repeated key at any nesting level.

    ``json.loads`` keeps the last value of a repeated key and drops the others, so a documented
    member could be shadowed without a trace.

    Raises:
        ValueError: When the text is not JSON or an object repeats a key.

    """
    return json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)


_MERGE_TAG = "tag:yaml.org,2002:merge"


class _StrictYamlLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses a mapping in which a key would be given twice."""

    def _member_keys(self, node: yaml.MappingNode) -> list[Any]:
        """List the keys a mapping node would hold once its merges are applied.

        The node is read as written, before merge keys (``<<``) are flattened away: flattening
        drops them, and with them the members of an operand that repeats a key, so a repeated
        merge key, a key repeated inside an operand, and a key that an operand shares with the
        mapping or with another operand would all pass unseen. Every one of them raises.
        """
        explicit: list[Any] = []
        merged: list[Any] = []
        merges = 0
        for key_node, value_node in node.value:
            if key_node.tag != _MERGE_TAG:
                explicit.append(self.construct_object(key_node, deep=True))
                continue
            merges += 1
            if merges > 1:
                self._refuse(node, "<<")
            operands = (
                value_node.value if isinstance(value_node, yaml.SequenceNode) else [value_node]
            )
            for operand in operands:
                if isinstance(operand, yaml.MappingNode):
                    merged.extend(self._member_keys(operand))
        keys = [*explicit, *merged]
        for position, key in enumerate(keys):
            if key in keys[:position]:
                self._refuse(node, key)
        return keys

    @staticmethod
    def _refuse(node: yaml.MappingNode, key: object) -> None:
        """Raise the error for a key that a mapping would hold twice."""
        context = "while constructing a mapping"
        problem = f"found duplicate key {key!r}"
        error = yaml.constructor.ConstructorError(
            context, node.start_mark, problem, node.start_mark
        )
        raise error

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        """Build a mapping, refusing a key that would be given twice, merges included."""
        self._member_keys(node)
        return super().construct_mapping(node, deep=deep)


def load_yaml(text: str) -> Any:  # noqa: ANN401
    """Parse documented YAML, refusing a repeated key at any nesting level.

    Raises:
        yaml.YAMLError: When the text is not YAML or a mapping repeats a key.

    """
    return yaml.load(text, Loader=_StrictYamlLoader)  # noqa: S506 - a SafeLoader subclass


def same_structure(parsed: object, approved: object) -> bool:
    """Whether two parsed structures are equal, scalar types included.

    Python treats ``True`` as equal to ``1`` and ``1.0`` as equal to ``1``, so ``enabled: 1``
    would compare equal to the approved ``enabled: true``. Here a value is equal only to a value
    of its own type.
    """
    if isinstance(parsed, dict) and isinstance(approved, dict):
        return parsed.keys() == approved.keys() and all(
            same_structure(parsed[key], approved[key]) for key in parsed
        )
    if isinstance(parsed, list) and isinstance(approved, list):
        return len(parsed) == len(approved) and all(
            same_structure(left, right) for left, right in zip(parsed, approved, strict=True)
        )
    return type(parsed) is type(approved) and parsed == approved


def json_fence(found: Example) -> Any:  # noqa: ANN401
    """Parse a JSON block in full and require it to equal the approved structure.

    The block must be advertised as ``json``: a fence that names another language is not an
    example a reader can use as JSON, whatever its body parses as.
    """
    assert found.item.kind == "fence", f"{found.entry.ref} is not a fenced block"
    assert found.item.language == "json", (
        f"{found.entry.ref}: the block is fenced as {found.item.language!r}, not 'json'"
    )
    parsed = load_json(found.fence_body)
    assert same_structure(parsed, found.entry.approved), (
        f"{found.entry.ref}: the documented JSON {parsed!r} differs from the approved "
        f"{found.entry.approved!r}"
    )
    return parsed


def comment_after_value(text: str, path: tuple[str, ...]) -> str:
    """Return the comment that follows the value of the key at ``path`` in a YAML text.

    The key's value is found in the parsed nodes and the comment must begin right after it on the
    same line, with only blanks and a flow separator between, so a comment that follows another
    member of the same line, or that stands on another key's line, does not belong to this key.

    Args:
        text: The YAML text.
        path: The keys that lead to the key, outermost first.

    Returns:
        The comment text without its ``#`` and surrounding blanks; empty when the value is not
        followed by one.

    Raises:
        AssertionError: When the path is not in the text or its value is not a scalar.

    """
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    for key in path:
        assert isinstance(node, yaml.MappingNode), f"{key!r} is not under a mapping in {path}"
        found = [value for name, value in node.value if name.value == key]
        assert len(found) == 1, f"{key!r} is not exactly once under {path}"
        node = found[0]
    assert isinstance(node, yaml.ScalarNode), f"the value of {path} is not a scalar"
    rest = text[node.end_mark.index :].split("\n", 1)[0]
    comment = re.match(r"[ \t]*,?[ \t]*#[ \t]?(?P<comment>.*)$", rest)
    return comment["comment"].strip() if comment else ""


def yaml_text(found: Example, member: str | None = None) -> str:
    """Return a YAML block or span as text after requiring it to equal the approved mapping.

    Args:
        found: The block or span.
        member: When the registry approves more than the mapping, the key that holds it.

    Returns:
        The documented text, unchanged.

    """
    if found.item.kind == "fence":
        assert found.item.language == "yaml", (
            f"{found.entry.ref}: the block is fenced as {found.item.language!r}, not 'yaml'"
        )
        text = found.fence_body
    else:
        text = found.text
    approved = found.entry.approved if member is None else found.entry.approved[member]
    parsed = load_yaml(text)
    assert same_structure(parsed, approved), (
        f"{found.entry.ref}: the documented YAML {parsed!r} differs from the approved {approved!r}"
    )
    return text


def json_members(found: Example) -> dict[str, Any]:
    """Parse an inline span of JSON members as one object and require the approved members."""
    parsed = load_json("{" + found.text + "}")
    assert same_structure(parsed, found.entry.approved), (
        f"{found.entry.ref}: the documented members {parsed!r} differ from the approved "
        f"{found.entry.approved!r}"
    )
    assert isinstance(parsed, dict)
    return parsed


@dataclass(frozen=True)
class ClientEntry:
    """A validated MCP client entry: the launch a client would perform."""

    command: str
    args: tuple[str, ...]
    env: Mapping[str, str]


def validate_client_entry(entry: object, *, vscode: bool) -> ClientEntry:
    """Validate a documented client entry as a client would.

    The members are a subset of ``command``, ``args``, ``env`` and ``type``, so a launch
    setting this harness does not implement (``cwd``, ``envFile``) fails here instead of being
    ignored. ``type`` is optional for an ``mcpServers`` entry and required, exactly ``stdio``,
    for a VS Code ``servers`` entry.

    Args:
        entry: The parsed entry.
        vscode: Whether the entry belongs to a VS Code ``servers`` object.

    Returns:
        The entry's launch.

    Raises:
        AssertionError: When the entry is not one a client would launch as this harness does.

    """
    assert isinstance(entry, dict), f"a client entry is an object, got {entry!r}"
    unknown = set(entry) - CLIENT_ENTRY_MEMBERS
    assert not unknown, f"launch settings this harness does not implement: {sorted(unknown)}"
    command = entry.get("command")
    assert isinstance(command, str), f"command must be a string, got {command!r}"
    args = entry.get("args", [])
    assert isinstance(args, list), f"args must be an array, got {args!r}"
    assert all(isinstance(arg, str) for arg in args), f"args must hold strings, got {args!r}"
    env = entry.get("env", {})
    assert isinstance(env, dict), f"env must be an object, got {env!r}"
    assert all(isinstance(value, str) for value in env.values()), f"env values are strings: {env!r}"
    if vscode:
        assert entry.get("type") == "stdio", f"a VS Code entry needs type 'stdio': {entry!r}"
    else:
        assert entry.get("type", "stdio") == "stdio", f"type must be 'stdio' if given: {entry!r}"
    return ClientEntry(command=command, args=tuple(args), env=dict(env))


def adapt_placeholder(entry: ClientEntry, placeholder: str, replacement: str) -> ClientEntry:
    """Replace the one documented placeholder path in an entry's ``env`` and nothing else.

    Args:
        entry: A validated entry.
        placeholder: The approved placeholder text; it must be present.
        replacement: The case file that takes its place.

    Returns:
        The adapted entry.

    """
    replaced = {
        key: (replacement if value == placeholder else value) for key, value in entry.env.items()
    }
    assert replaced != dict(entry.env), (
        f"the placeholder {placeholder!r} is not in {dict(entry.env)}"
    )
    return ClientEntry(entry.command, entry.args, replaced)


def client_environment(
    entry: ClientEntry,
    home: Path,
    case_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the environment a client gives the launched server.

    The documented ``env`` members are applied over the case's own variables, as a client
    does: the documented value wins over a case variable of the same name.

    Args:
        entry: The entry being launched.
        home: The temporary ``HOME``.
        case_env: The case's own variables.

    Returns:
        The exact environment of the process.

    """
    env = hermetic_env(home, case_env)
    env.update(entry.env)
    return env


async def create_database(path: Path) -> None:
    """Create an empty engrava database file at ``path`` through the library."""
    async with open_store(path):
        pass


def thought_count(path: Path) -> int:
    """Count the thoughts stored in a database file, reading it without writing."""
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT COUNT(*) FROM thought").fetchone()
    finally:
        connection.close()
    assert row is not None
    return int(row[0])


def replace_scalar(text: str, path: tuple[str, ...], replacement: str) -> str:
    """Replace the scalar at ``path`` in a YAML text, and that scalar alone, by a quoted string.

    The scalar is found in the parsed nodes and only its source span is replaced, so a comment, a
    quote or a second occurrence of the same characters elsewhere in the text is left alone. The
    replacement is written as a double-quoted scalar, which keeps any path safe. The result is read
    back: the scalar must be the replacement and every other member must be unchanged.

    Raises:
        AssertionError: When the path is not in the text or its value is not a scalar.

    """
    before = load_yaml(text)
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    for key in path:
        assert isinstance(node, yaml.MappingNode), f"{key!r} is not under a mapping in {path}"
        found = [value for name, value in node.value if name.value == key]
        assert len(found) == 1, f"{key!r} is not exactly once under {path}"
        node = found[0]
    assert isinstance(node, yaml.ScalarNode), f"the value of {path} is not a scalar"
    changed = text[: node.start_mark.index] + json.dumps(replacement) + text[node.end_mark.index :]
    after = load_yaml(changed)
    expected = before
    target = after
    for key in path[:-1]:
        expected, target = expected[key], target[key]
    assert target[path[-1]] == replacement, f"{path} did not become {replacement!r}"
    target[path[-1]] = expected[path[-1]]
    assert same_structure(after, before), f"the replacement changed another member: {after!r}"
    return changed


def yaml_with_database(fragment: str, database: Path) -> str:
    """Add a ``database`` mapping to the root mapping of a documented YAML fragment, unchanged.

    The sibling is inserted at the source boundary of the root node: after the last line of a block
    mapping, in its own indentation, or before the closing brace of a flow mapping, after a comma
    it needs and none it has. Every character of the documented text stays as it was (quotes,
    flow braces, comments), so the server parses the extracted fragment and not a serialization of
    it. The result is read back: every original member must be unchanged and of its own type, plus
    the sibling and nothing else. A fragment that is not a mapping, or that already holds a
    ``database`` key, fails.

    Args:
        fragment: The documented YAML text.
        database: The case's database file.

    Returns:
        The configuration file text.

    """
    parsed = load_yaml(fragment)
    assert isinstance(parsed, dict), f"the documented fragment is not a mapping: {parsed!r}"
    assert "database" not in parsed, "the documented fragment collides with the fixture sibling"
    root = yaml.compose(fragment, Loader=yaml.SafeLoader)
    assert isinstance(root, yaml.MappingNode)
    path = json.dumps(str(database))
    if root.flow_style:
        close = root.end_mark.index - 1
        assert fragment[close] == "}", f"the flow mapping does not end with a brace: {fragment!r}"
        last = root.value[-1][1].end_mark.index
        needs_comma = "," not in re.sub(r"#[^\n]*", "", fragment[last:close])
        sibling = f"{', ' if needs_comma else ' '}database: {{path: {path}}}"
        text = fragment[:close] + sibling + fragment[close:]
        preserved = text.replace(sibling, "", 1) == fragment
    else:
        indent = " " * root.start_mark.column
        sibling = f"{indent}database:\n{indent}  path: {path}\n"
        text = fragment.rstrip("\n") + "\n" + sibling
        preserved = text.startswith(fragment.rstrip("\n"))
    assert preserved, "the fixture changed the documented text"
    result = load_yaml(text)
    assert same_structure(
        {key: value for key, value in result.items() if key != "database"}, parsed
    ), f"the fixture changed a documented member: {result!r} from {parsed!r}"
    assert result["database"] == {"path": str(database)}
    return text
