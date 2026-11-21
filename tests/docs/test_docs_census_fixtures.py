"""Negative fixtures for the census: each change of a fixture document must fail as stated.

A fixture is a small document and a registry that approves everything the document holds. The
base document passes the census. Each change below is made to the document alone, and the census
must fail with the stated code and name the changed item's key, so a way of adding an example the
census does not see would show up here as a test that no longer fails.
"""

from __future__ import annotations

import hashlib
import importlib
import re
from dataclasses import replace

import pytest

from tests.docs import census
from tests.docs.census import Discovery, discover, make_key, split_table_row
from tests.docs.registry import (
    Entry,
    Example,
    Failure,
    Registry,
    check_census,
    current_texts,
    refresh,
    repo_discoveries,
)
from tests.docs.shellwords import parse_command_line, parse_span_command

NAME = "FIXTURE.md"

BASE = """\
<!-- mcp-name: fixture/server -->

# Title

Intro with `alpha` and a plain sentence.

## Tools

| Goal | Command |
|---|---|
| Run it | `uvx fixture-server` |

- First item with `beta`.
- Second item:
  ```bash
  uvx fixture-server
  ```

```bash
engrava-mcp          # console script
```
"""

_NAME_FORBIDDEN = re.compile(r"[\s{=<>]|:\s")


def approve(discovery: Discovery, *, as_name: set[str] | None = None) -> Registry:
    """Build a registry that approves every item of a fixture document.

    Args:
        discovery: The fixture's discovery.
        as_name: Span texts to register as ``NAME`` even where the lexical rule forbids it.

    Returns:
        The registry.

    """
    entries = []
    for item in discovery.items:
        if item.kind == "span":
            name = (as_name and item.text in as_name) or not _NAME_FORBIDDEN.search(item.text)
            disposition, reason = ("NAME", "") if name else ("LABEL", "a fixture label")
            entries.append(Entry(item.key, item.digest, disposition, reason=reason))
        elif item.kind == "prose":
            entries.append(Entry(item.key, item.digest, "PROSE", confirmed=True))
        elif item.kind == "fence":
            entries.append(Entry(item.key, item.digest, "EXEMPT", reason="diagram"))
        else:
            entries.append(Entry(item.key, item.digest, "EXEMPT", reason="counter-example"))
    return Registry(entries)


def _base() -> tuple[Discovery, Registry]:
    discovery = discover(NAME, BASE)
    return discovery, approve(discovery)


def _failures(changed: str, registry: Registry) -> list[Failure]:
    return check_census({NAME: discover(NAME, changed)}, registry)


def _codes(failures: list[Failure]) -> set[str]:
    return {failure.code for failure in failures}


def test_the_base_fixture_passes_the_census() -> None:
    """The unchanged fixture has no failure, so every failure below is caused by its change."""
    discovery, registry = _base()
    assert discovery.refusals == []
    assert check_census({NAME: discovery}, registry) == []


def test_a_new_code_span_with_a_such_as_value_has_no_entry() -> None:
    """``such as `uvx misspelled-server``` adds a span that nothing approved."""
    _discovery, registry = _base()
    failures = _failures(
        BASE.replace("a plain sentence.", "a plain sentence, such as `uvx misspelled-server`."),
        registry,
    )
    key = make_key("span", NAME, (1,), "body/b1/k2")
    assert (
        Failure("missing entry", key, next(f.detail for f in failures if f.key == key)) in failures
    )
    assert any(
        f.code == "stale digest" and f.key == make_key("prose", NAME, (1,), "body/b1")
        for f in failures
    )


def test_a_new_occurrence_of_an_approved_name_has_no_entry() -> None:
    """A second ``alpha`` is a new key: an approved text does not approve its next occurrence."""
    _discovery, registry = _base()
    failures = _failures(
        BASE.replace("a plain sentence.", "a plain sentence about `alpha`."), registry
    )
    assert any(
        f.code == "missing entry" and f.key == make_key("span", NAME, (1,), "body/b1/k2")
        for f in failures
    )


def test_a_fence_inside_a_list_item_is_found_and_registered_once_it_is_approved() -> None:
    """An unregistered fence in a list item has no entry; the same fence, registered, passes."""
    changed = BASE.replace(
        "- First item with `beta`.\n",
        "- First item with `beta`.\n  ```bash\n  uvx other-server\n  ```\n",
    )
    discovery, registry = _base()
    failures = _failures(changed, registry)
    assert any(
        f.code == "missing entry" and f.key.startswith("fence|FIXTURE.md|1.1|body/b")
        for f in failures
    )
    changed_discovery = discover(NAME, changed)
    assert check_census({NAME: changed_discovery}, approve(changed_discovery)) == []
    assert changed_discovery.of_kind("fence")[0].key != discovery.of_kind("fence")[0].key


def test_a_multi_word_span_registered_as_a_name_breaks_the_lexical_rule() -> None:
    """``two words`` cannot be an identifier: registering it as NAME fails the lexical rule."""
    changed = BASE.replace("`beta`", "`two words`")
    discovery = discover(NAME, changed)
    registry = approve(discovery, as_name={"two words"})
    failures = check_census({NAME: discovery}, registry)
    assert [f.code for f in failures] == ["lexical rule"]
    assert failures[0].key == make_key("span", NAME, (1, 1), "body/b2.1/k1")


def test_a_registered_span_with_its_text_changed_has_a_stale_digest() -> None:
    """Changing ``alpha`` to another word leaves the entry's digest behind."""
    _discovery, registry = _base()
    failures = _failures(BASE.replace("`alpha`", "`gamma`"), registry)
    assert any(
        f.code == "stale digest" and f.key == make_key("span", NAME, (1,), "body/b1/k1")
        for f in failures
    )


def test_an_unformatted_example_in_a_registered_paragraph_changes_its_digest() -> None:
    """Adding ``run uvx misspelled-server`` as plain words stales the paragraph's prose entry."""
    _discovery, registry = _base()
    failures = _failures(
        BASE.replace(
            "a plain sentence.", "a plain sentence, for example run uvx misspelled-server."
        ),
        registry,
    )
    assert [(f.code, f.key) for f in failures] == [
        ("stale digest", make_key("prose", NAME, (1,), "body/b1"))
    ]


def _refused(changed: str) -> list[Failure]:
    discovery = discover(NAME, changed)
    return [f for f in check_census({NAME: discovery}, approve(discovery)) if f.code == "refused"]


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("uvx fixture-server && uvx other", "outside quotes"),
        ('engrava-mcp "${ENGRAVA_MCP_CONFIG:?}"', "expansion"),
        ("uvx fixture-server \\", "line continuation"),
        ("ENGRAVA_MCP_READ_ONLY=1 engrava-mcp", "assignment prefix"),
        ("DEMO+=ok printenv DEMO", "assignment prefix"),
        ("if true", "reserved word"),
        ("coproc true", "reserved word"),
    ],
)
def test_a_bash_line_outside_the_grammar_is_refused(line: str, reason: str) -> None:
    """Operators, expansions, continuations, assignments and reserved words are refused by key."""
    changed = BASE.replace("engrava-mcp          # console script", line)
    failures = _refused(changed)
    assert len(failures) == 1, failures
    assert failures[0].key == make_key("command", NAME, (1, 1), "body/b4/L1")
    assert reason in failures[0].detail


def test_an_indented_code_block_is_refused() -> None:
    """``    uvx misspelled-server`` after a paragraph is a token type the census will not read."""
    changed = BASE.replace(
        "Intro with `alpha` and a plain sentence.\n",
        "Intro with `alpha` and a plain sentence.\n\n    uvx misspelled-server\n",
    )
    failures = _refused(changed)
    assert len(failures) == 1, failures
    assert "indented code block" in failures[0].detail
    assert failures[0].key.startswith("block|FIXTURE.md|1|body/b")


def test_a_command_with_a_hash_word_is_one_word_and_its_digest_goes_stale() -> None:
    """``engrava-mcp#typo`` is one word: stale digest first, then the approved argv refuses it."""
    discovery = discover(NAME, BASE)
    registry = approve(discovery)
    key = make_key("command", NAME, (1, 1), "body/b4/L1")
    approved = replace(next(e for e in registry.entries if e.key == key), argv=("engrava-mcp",))
    registry = Registry([approved if e.key == key else e for e in registry.entries])
    changed = BASE.replace("engrava-mcp          #", "engrava-mcp#typo          #")
    failures = check_census({NAME: discover(NAME, changed)}, registry)
    fence_key = make_key("fence", NAME, (1, 1), "body/b4")
    assert {(f.code, f.key) for f in failures} == {
        ("stale digest", key),
        ("stale digest", fence_key),
    }

    refreshed, _report = refresh(registry, {NAME: discover(NAME, changed)})
    assert check_census({NAME: discover(NAME, changed)}, refreshed) == []
    item = discover(NAME, changed).by_key()[key]
    assert item.command is not None
    assert item.command.argv == ("engrava-mcp#typo",)
    with pytest.raises(AssertionError, match="differs from the approved argv"):
        _ = Example(next(e for e in refreshed.entries if e.key == key), item).argv


def test_a_third_cell_in_a_two_column_row_is_refused() -> None:
    """``| ... | `pip install misspelled-server` |`` beyond the header's width is refused."""
    changed = BASE.replace(
        "| Run it | `uvx fixture-server` |",
        "| Run it | `uvx fixture-server` | `pip install misspelled-server` |",
    )
    failures = _refused(changed)
    assert len(failures) == 1
    assert "3 cells under a header of 2" in failures[0].detail
    assert failures[0].key == make_key("block", NAME, (1, 1), "body/b1/r2")


def test_a_pipe_inside_a_code_span_does_not_hide_a_third_cell() -> None:
    """A pipe in a code span splits a cell for a reader, so the command after it is a third cell."""
    changed = BASE.replace(
        "| Run it | `uvx fixture-server` |",
        "| Run it | `uvx fixture-server` (also try `pip check | pip install misspelled-server`) |",
    )
    failures = _refused(changed)
    assert len(failures) == 1
    assert "cells under a header of 2" in failures[0].detail
    assert failures[0].key == make_key("block", NAME, (1, 1), "body/b1/r2")


def test_a_footnote_definition_is_refused() -> None:
    """``Launch.[^cli]`` with a definition whose body is a code span is a reference definition."""
    changed = BASE + "\nLaunch.[^cli]\n\n[^cli]: `pip install misspelled-server`\n"
    failures = _refused(changed)
    assert any("footnote definition" in f.detail for f in failures)
    assert any(f.key.startswith("block|FIXTURE.md|-|line") for f in failures)


def test_a_link_reference_definition_is_refused() -> None:
    """A ``[name]: target`` line defines a link the census would not follow."""
    failures = _refused(BASE + "\nSee [docs].\n\n[docs]: https://example.invalid/\n")
    assert any("link reference or footnote definition" in f.detail for f in failures)


def test_an_escaped_character_and_an_entity_are_text_not_refusals() -> None:
    """A backslash escape and a character reference are plain text, not refusals."""
    discovery = discover(NAME, "# T\n\nA star \\* and an ampersand &amp; stay `alpha` text.\n")
    assert discovery.refusals == []
    assert [item.text for item in discovery.of_kind("span")] == ["alpha"]


def test_a_block_quote_and_a_thematic_break_are_refused() -> None:
    """Block types outside the closed list are refused, not walked past."""
    assert any("blockquote" in f.detail for f in _refused(BASE + "\n> quoted `uvx other`\n"))
    assert any("hr" in f.detail for f in _refused(BASE + "\n---\n"))


def test_the_keys_of_a_list_item_the_root_comment_and_inline_html_are_fixed() -> None:
    """The serialization of keys is pinned for a list item, the root block and two inline tags."""
    keys = {item.key for item in discover(NAME, BASE).items}
    assert make_key("prose", NAME, (), "body/b1") in keys, (
        "the root comment is a block of the root section"
    )
    assert make_key("prose", NAME, (1, 1), "body/b3.1") in keys, (
        "the list item is block 3; its paragraph is child 1"
    )
    assert make_key("fence", NAME, (1, 1), "body/b3.2") in keys, "... and its fence is child 2"
    assert make_key("command", NAME, (1, 1), "body/b3.2/L1") in keys
    html = {item.key for item in discover(NAME, "# T\n\nUse <kbd>uvx</kbd>.\n").of_kind("prose")}
    assert make_key("prose", NAME, (1,), "body/b1") in html
    assert make_key("prose", NAME, (1,), "body/b1/h1") in html
    assert make_key("prose", NAME, (1,), "body/b1/h2") in html


def test_a_heading_inside_a_list_item_gives_its_text_and_spans_their_keys() -> None:
    """``- ### Run `pip check` now`` is read: its text and its span are items of the item."""
    discovery = discover(NAME, "# T\n\n- ### Run `pip check` now\n- Plain.\n")
    assert not discovery.refusals
    items = discovery.by_key()
    heading = items[make_key("prose", NAME, (1,), "body/b1.1")]
    assert heading.text == "Run `pip check` now"
    span = items[make_key("span", NAME, (1,), "body/b1.1/k1")]
    assert span.text == "pip check"
    assert make_key("prose", NAME, (1,), "body/b2.1") in items, "the next item keeps its ordinal"
    _discovery, registry = _base()
    failures = _failures(
        BASE.replace("- First item with `beta`.", "- ### First item with `beta`."), registry
    )
    assert not any(f.code == "refused" for f in failures), failures


# ----- the command grammar ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "argv", "annotation"),
    [
        ("uvx engrava-mcp", ("uvx", "engrava-mcp"), ""),
        (
            'uvx --from "engrava-mcp[hf]"  engrava-mcp   # label (x)',
            ("uvx", "--from", "engrava-mcp[hf]", "engrava-mcp"),
            "label (x)",
        ),
        ("engrava-mcp#typo", ("engrava-mcp#typo",), ""),
        ("pip install 'engrava-mcp[local]'", ("pip", "install", "engrava-mcp[local]"), ""),
        ("cd engrava-mcp", ("cd", "engrava-mcp"), ""),
    ],
)
def test_literal_words_are_split_as_bash_would(
    line: str, argv: tuple[str, ...], annotation: str
) -> None:
    """Literal words give the argument vector bash runs; the comment is kept as the annotation."""
    parsed = parse_command_line(line)
    assert not isinstance(parsed, str)
    assert parsed is not None
    assert parsed.argv == argv
    assert parsed.annotation == annotation


@pytest.mark.parametrize("line", ["", "   ", "# only a comment"])
def test_a_blank_or_comment_line_is_not_a_command(line: str) -> None:
    """Blank lines and comment-only lines carry no command."""
    assert parse_command_line(line) is None


@pytest.mark.parametrize(
    "text",
    [
        "echo $HOME",
        "echo `date`",
        "ls *.py",
        "cat < file",
        "a | b",
        "a; b",
        "~/bin/x",
        "echo {a,b}",
        "'unterminated",
        "echo '$HOME'",
        "echo '`date`'",
        "echo engrava-mcp\u00a0",
        "engrava-mcp\u00a0   # label",
    ],
)
def test_everything_bash_would_interpret_is_refused(text: str) -> None:
    """Expansions (quoted or not), globs, tildes, braces, open quotes and U+00A0 are refused."""
    assert isinstance(parse_command_line(text), str)
    assert isinstance(parse_span_command(text), str)


def test_the_windows_annotation_marks_a_powershell_line_that_is_not_split() -> None:
    """``# Windows`` keeps the raw text, backslashes included, and no argument vector."""
    parsed = parse_command_line(".venv\\Scripts\\Activate.ps1    # Windows")
    assert not isinstance(parsed, str)
    assert parsed is not None
    assert parsed.is_powershell
    assert parsed.raw == ".venv\\Scripts\\Activate.ps1"


# ----- table rows are split as the table parser splits them ---------------------------------------

ROWS = [
    "| a | b |",
    "a | b",
    "| a | b | c |",
    "| x | win\\\\|y |",
    "| x | win\\|y |",
    "| x | win\\\\\\|y |",
    "| x | y\\|",
    "| x | y \\\\|",
    "|| x |",
    "| `a | b` | c |",
    "  | a | b |  ",
    "| a |",
]


@pytest.mark.parametrize("row", ROWS)
def test_a_row_is_split_into_the_cells_the_table_parser_counts(row: str) -> None:
    """The census splits a row as the parser's own splitter does, backslash runs included."""
    parser = importlib.import_module("markdown_it.rules_block.table")
    expected = parser.escapedSplit(row.strip())
    if expected and expected[0] == "":
        expected.pop(0)
    if expected and expected[-1] == "":
        expected.pop()
    assert len(split_table_row(row)) == len(expected), row


def test_two_backslashes_before_a_pipe_leave_the_pipe_escaped_for_the_parser() -> None:
    """``win\\|y`` is one cell to the parser, so the row has the header's two cells, not three."""
    changed = BASE.replace("| Run it | `uvx fixture-server` |", "| Run it | win\\\\|y |")
    discovery = discover(NAME, changed)
    assert [
        refusal for refusal in discovery.refusals if "cells under a header" in refusal.message
    ] == []
    assert len(split_table_row("| Run it | win\\\\|y |")) == 2


def test_a_real_third_cell_after_backslashes_is_still_refused() -> None:
    """A pipe that is not preceded by a backslash still starts a cell."""
    changed = BASE.replace(
        "| Run it | `uvx fixture-server` |", "| Run it | win\\\\ | `pip install z` |"
    )
    assert any("3 cells under a header of 2" in f.detail for f in _refused(changed))


def test_a_list_item_is_an_item_of_its_own_even_when_it_is_empty() -> None:
    """An empty item appended to a list has no entry; the item's digest is of its own (no) text."""
    _discovery, registry = _base()
    failures = _failures(BASE.replace("- Second item:\n", "-\n- Second item:\n"), registry)
    assert any(
        f.code == "missing entry" and f.key.startswith("prose|FIXTURE.md|1.1|body/b")
        for f in failures
    )
    discovery = discover(NAME, BASE)
    items = discovery.by_key()
    wrappers = [
        make_key("prose", NAME, (1, 1), "body/b2"),
        make_key("prose", NAME, (1, 1), "body/b3"),
    ]
    assert [items[key].text for key in wrappers] == ["", ""]
    assert [items[key].digest for key in wrappers] == [hashlib.sha256(b"").hexdigest()] * 2
    assert items[make_key("prose", NAME, (1, 1), "body/b2.1")].text == "First item with `beta`."
    changed = _failures(BASE.replace("- First item", "- Other item"), registry)
    assert any(
        f.code == "stale digest" and f.key == make_key("prose", NAME, (1, 1), "body/b2.1")
        for f in changed
    )


LEADS = """\
# T

```bash
# Run it
uvx fixture-server
uvx fixture-server --refresh   # again

# Then clean up
# and check
pip check
```
"""


def test_the_standalone_comments_above_a_command_lead_the_commands_below_them() -> None:
    """A comment-only line labels the commands under it, up to the next run of comments."""
    leads = {
        item.command.raw: item.lead
        for item in discover(NAME, LEADS).of_kind("command")
        if item.command is not None
    }
    assert leads == {
        "uvx fixture-server": ("Run it",),
        "uvx fixture-server --refresh": ("Run it",),
        "pip check": ("Then clean up", "and check"),
    }


def _lead_example(text: str, lead: list[str]) -> Example:
    item = next(i for i in discover(NAME, text).of_kind("command") if i.command.raw == "pip check")
    entry = Entry(
        item.key, item.digest, "TESTED", ref="X", argv=("pip", "check"), approved={"lead": lead}
    )
    return Example(entry, item)


def test_a_command_is_read_with_the_comments_that_label_it() -> None:
    """The binding compares the comments above a command with the approved ones."""
    approved = ["Then clean up", "and check"]
    assert _lead_example(LEADS, approved).argv == ["pip", "check"]
    swapped = LEADS.replace("# Then clean up", "# Windows PowerShell only")
    with pytest.raises(AssertionError, match="comments above the command"):
        _ = _lead_example(swapped, approved).argv
    unlabelled = LEADS.replace("# Then clean up\n# and check\n", "")
    with pytest.raises(AssertionError, match="comments above the command"):
        _ = _lead_example(unlabelled, approved).argv


def test_a_file_inventory_table_is_ordinary_names() -> None:
    """A table that lists files has no example for a file name to label: the names are NAMEs."""
    text = "# T\n\n| File | Purpose |\n|---|---|\n| `README.md` | Project overview |\n"
    discovery = discover(NAME, text)
    assert check_census({NAME: discovery}, approve(discovery)) == []


def _with_the_span_tested(registry: Registry, span_key: str, *, cell: str | None) -> Registry:
    """A registry that tests the span and, given ``cell``, approves its cell as that text."""
    entries = []
    for entry in registry.entries:
        if entry.key == span_key:
            entry = replace(entry, disposition="TESTED", ref="X", tests=("t::t",))  # noqa: PLW2901
        elif (
            cell is not None and entry.key == span_key.replace("span|", "prose|").rsplit("/k", 1)[0]
        ):
            entry = replace(  # noqa: PLW2901
                entry, disposition="TESTED", ref="X.cell", tests=("t::t",), approved=cell
            )
        entries.append(entry)
    return replace(registry, entries=entries)


def test_a_tested_span_in_a_table_cell_needs_its_whole_cell_approved() -> None:
    """The cell of a tested span has its text approved, and the text must still be it."""
    discovery, registry = _base()
    span = make_key("span", NAME, (1, 1), "body/b1/r2c2/k1")
    cell = make_key("prose", NAME, (1, 1), "body/b1/r2c2")
    bare = check_census({NAME: discovery}, _with_the_span_tested(registry, span, cell=None))
    assert [(f.code, f.key) for f in bare if f.code == "unapproved cell"] == [
        ("unapproved cell", cell)
    ]
    text = discovery.by_key()[cell].text
    approved = _with_the_span_tested(registry, span, cell=text)
    assert check_census({NAME: discovery}, approved) == []
    reversed_meaning = BASE.replace("| `uvx fixture-server` |", "| never `uvx fixture-server` |")
    changed = discover(NAME, reversed_meaning)
    failures = check_census({NAME: changed}, approved)
    assert [f.code for f in failures if f.key == cell and f.code != "stale digest"] == [
        "approved text differs"
    ]


def _nested_list(depth: int, *, fence: bool) -> str:
    """A list ``depth`` levels deep, with a fence holding one command at the innermost level."""
    lines = ["  " * level + f"- level {level}" for level in range(depth)]
    text = "# T\n\n" + "\n".join(lines) + "\n"
    if fence:
        pad = "  " * depth
        text += f"{pad}```bash\n{pad}pip install misspelled-server\n{pad}```\n"
    return text


def test_a_fence_ten_levels_down_is_found_and_one_below_the_parsers_limit_is_refused() -> None:
    """The parser's default limit hides a fence ten list levels down; the census must not."""
    found = discover(NAME, _nested_list(10, fence=True))
    assert not found.refusals
    assert [item.command.raw for item in found.of_kind("command") if item.command] == [
        "pip install misspelled-server"
    ]
    assert len(found.of_kind("fence")) == 1
    too_deep = discover(NAME, _nested_list(60, fence=True))
    refused = {refusal.key: refusal.message for refusal in too_deep.refusals}
    assert "limit" in refused[make_key("block", NAME, (), "nesting")]
    assert discover(NAME, _nested_list(60, fence=False)).refusals, "depth alone is refused"


TITLE = "For example, run uvx misspelled-server"


@pytest.mark.parametrize(
    ("plain", "titled"),
    [
        (
            "See [the protocol](https://example.org).",
            f'See [the protocol](https://example.org "{TITLE}").',
        ),
        (
            "See ![logo](https://example.org/i.png).",
            f'See ![logo](https://example.org/i.png "{TITLE}").',
        ),
    ],
    ids=["link", "image"],
)
def test_a_link_or_image_title_is_part_of_the_prose_the_digest_covers(
    plain: str, titled: str
) -> None:
    """A title is shown to the reader, so adding one changes the paragraph's text and digest."""
    before = discover(NAME, f"# T\n\n{plain}\n")
    after = discover(NAME, f"# T\n\n{titled}\n")
    assert not after.refusals
    key = make_key("prose", NAME, (1,), "body/b1")
    assert TITLE in after.by_key()[key].text
    assert after.by_key()[key].digest != before.by_key()[key].digest


def test_text_the_items_do_not_hold_is_refused_whatever_the_parser_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Were a title dropped again, the words of the source that no item holds are refused."""
    original = census.render_inline

    def without_titles(node: object) -> str:
        return original(node).replace(f' "{TITLE}"', "")  # type: ignore[arg-type]

    monkeypatch.setattr(census, "render_inline", without_titles)
    text = f'# T\n\nSee [the protocol](https://example.org "{TITLE}").\n'
    refused = [
        refusal for refusal in discover(NAME, text).refusals if refusal.key.endswith("coverage")
    ]
    assert len(refused) == 1
    assert "misspelled" in refused[0].message
    monkeypatch.undo()
    assert not discover(NAME, text).refusals
    assert not discover(NAME, BASE).refusals


LINK = "See [Model Context Protocol](https://modelcontextprotocol.io) now."


@pytest.mark.parametrize(
    ("plain", "markup", "name"),
    [
        (LINK, LINK.replace("[Model", "\\[Model"), "escaped opening bracket"),
        ("Run `pip check` now.", "Run \\`pip check\\` now.", "escaped backticks"),
        ("Run *this* now.", "Run \\*this\\* now.", "escaped emphasis"),
        ("Use <kbd>uvx</kbd> now.", "Use \\<kbd>uvx\\</kbd> now.", "escaped html"),
    ],
    ids=["bracket", "backticks", "emphasis", "html"],
)
def test_text_and_markup_that_look_alike_do_not_share_a_digest(
    plain: str, markup: str, name: str
) -> None:
    """A link, a code span, emphasis or HTML written as literal text is not the same item."""
    key = make_key("prose", NAME, (1,), "body/b1")
    before = discover(NAME, f"# T\n\n{plain}\n").by_key()[key]
    after = discover(NAME, f"# T\n\n{markup}\n").by_key()[key]
    assert before.text != after.text, name
    assert before.digest != after.digest, name


def test_the_hyperlink_of_a_real_paragraph_cannot_be_escaped_without_a_new_digest() -> None:
    """Escaping the opening bracket of the README's own Model Context Protocol link is seen."""
    discovery = repo_discoveries()["README.md"]
    paragraph = next(
        item
        for item in discovery.of_kind("prose")
        if "[Model Context Protocol](" in item.text and item.key.count("/") == 1
    )
    lines = current_texts()["README.md"].split("\n")
    start = paragraph.line - 1
    lines[start : start + 1] = [lines[start].replace("[Model", "\\[Model", 1)]
    changed = discover("README.md", "\n".join(lines)).by_key()[paragraph.key]
    assert changed.digest != paragraph.digest
    assert "\\[Model Context Protocol]" in changed.text


@pytest.mark.parametrize(
    "source",
    [
        "See [the docs](https://example.org/d?lang=en&notebook=true) now.",
        "Write `&#65;` and `&amp;` to show the characters.",
        "A literal &amp; ampersand, a &copy; sign and a &#x41; letter.",
        "A star \\* and a bracket \\[ are escaped.",
        "A reference &notanentity; stays as written.",
    ],
    ids=["url-query", "code-entities", "entities", "escapes", "non-entity"],
)
def test_valid_markdown_the_items_fully_represent_is_not_refused_as_dropped_text(
    source: str,
) -> None:
    """The coverage check reads entities and escapes where the parser does, not everywhere."""
    assert not discover(NAME, f"# T\n\n{source}\n").refusals, source


def test_an_html_block_is_hashed_as_the_parser_holds_it() -> None:
    """The root comment keeps the newline that ends its token, so the digest covers all of it."""
    comment = discover(NAME, BASE).by_key()[make_key("prose", NAME, (), "body/b1")]
    assert comment.text == "<!-- mcp-name: fixture/server -->\n"


def test_a_no_break_space_after_a_command_word_is_refused_not_trimmed() -> None:
    """Bash keeps U+00A0 in the word, so a line that holds one is refused by key, never stripped."""
    changed = BASE.replace(
        "engrava-mcp          # console script", "engrava-mcp\u00a0         # console script"
    )
    failures = _refused(changed)
    assert len(failures) == 1, failures
    assert failures[0].key == make_key("command", NAME, (1, 1), "body/b4/L1")
    assert "outside quotes" in failures[0].detail
