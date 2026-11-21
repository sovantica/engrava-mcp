"""Structured examples are parsed in full: a repeated key is an error, never a silent override.

A JSON or YAML example that repeats a key keeps only the last value in an ordinary parse, so a
documented member could be shadowed and the comparison with the approved members would still
pass. The helpers the bindings use refuse a repeated key at every nesting level, in a fenced
block and in an inline fragment alike.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from tests.docs.census import Item
from tests.docs.registry import Entry, Example, example
from tests.docs.support import (
    comment_after_value,
    json_fence,
    json_members,
    load_json,
    load_yaml,
    require_library_import,
    same_structure,
    yaml_text,
    yaml_with_database,
)

if TYPE_CHECKING:
    from pathlib import Path


def _fence(language: str, body: str, approved: object) -> Example:
    entry = Entry("k", "d", "TESTED", ref="X", approved=approved)
    return Example(entry, Item("fence", "k", f"{language}\n{body}", 1, language=language))


def _span(text: str, approved: object) -> Example:
    return Example(
        Entry("k", "d", "TESTED", ref="X", approved=approved), Item("span", "k", text, 1)
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"command": "broken", "command": "engrava-mcp"}',
        '{"servers": {"engrava": {"command": "a", "env": {}, "command": "b"}}}',
        '{"outer": [{"k": 1, "k": 2}]}',
    ],
)
def test_a_repeated_json_key_is_refused_at_every_level(text: str) -> None:
    """The first, a nested and an array-held object are all refused."""
    with pytest.raises(ValueError, match="duplicate key"):
        load_json(text)


@pytest.mark.parametrize(
    "text",
    [
        "provider: misspelled\nprovider: openai-compatible\n",
        "embeddings:\n  model: a\n  provider: x\n  model: b\n",
        "items:\n  - a: 1\n    a: 2\n",
        "{a: 1, a: 2}\n",
        "embeddings:\n  <<: {}\n  <<: {}\n  provider: x\n",
        "base: &b {k: 1}\nuse:\n  <<: *b\n  <<: *b\n",
        "embeddings:\n  provider: x\n  <<: {model: misspelled, model: right}\n",
        "base: &b {model: misspelled, model: right}\nuse:\n  <<: *b\n  provider: x\n",
        "base: &b {model: a}\nuse:\n  model: b\n  <<: *b\n",
        "a: &a {k: 1}\nb: &b {k: 2}\nuse:\n  <<: [*a, *b]\n",
        "inner: &i {k: 1, k: 2}\nmid: &m\n  <<: *i\nuse:\n  <<: *m\n",
        "base: &b {a: 1}\nmid: &m\n  <<: *b\n  a: 2\nuse:\n  <<: *m\n",
    ],
)
def test_a_repeated_yaml_key_is_refused_at_every_level(text: str) -> None:
    """Block mappings, nested mappings, mappings in a sequence and flow mappings are refused."""
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_yaml(text)


def test_documents_without_a_repeated_key_load_as_before() -> None:
    """Distinct keys, equal values and the same key in different objects are not duplicates."""
    assert load_json('{"a": {"k": 1}, "b": {"k": 1}}') == {"a": {"k": 1}, "b": {"k": 1}}
    assert load_yaml("a:\n  k: 1\nb:\n  k: 1\n") == {"a": {"k": 1}, "b": {"k": 1}}
    assert load_yaml("journal: {enabled: true}\n") == {"journal": {"enabled": True}}
    merged = load_yaml("base: &b {k: 1}\nuse:\n  <<: *b\n  extra: 2\n")
    assert merged["use"] == {"k": 1, "extra": 2}
    several = load_yaml("a: &a {k: 1}\nb: &b {j: 2}\nuse:\n  <<: [*a, *b]\n  extra: 3\n")
    assert several["use"] == {"k": 1, "j": 2, "extra": 3}


def test_a_fenced_json_block_that_repeats_a_member_fails_before_the_comparison() -> None:
    """The repeated ``command`` fails even though the last value equals the approved one."""
    approved = {"command": "engrava-mcp"}
    assert json_fence(_fence("json", '{"command": "engrava-mcp"}\n', approved)) == approved
    with pytest.raises(ValueError, match="duplicate key 'command'"):
        json_fence(_fence("json", '{"command": "broken", "command": "engrava-mcp"}\n', approved))


def test_a_fenced_yaml_block_that_repeats_a_member_fails_before_the_comparison() -> None:
    """The repeated ``provider`` fails even though the last value equals the approved one."""
    approved = {"provider": "openai-compatible"}
    ok = _fence("yaml", "provider: openai-compatible\n", approved)
    assert yaml_text(ok) == "provider: openai-compatible\n"
    with pytest.raises(yaml.YAMLError, match="duplicate key 'provider'"):
        yaml_text(_fence("yaml", "provider: misspelled\nprovider: openai-compatible\n", approved))


def test_inline_members_that_repeat_a_key_are_refused() -> None:
    """The members of an inline fragment are parsed as one object and may not repeat a key."""
    approved = {"command": "uvx", "args": ["engrava-mcp"]}
    assert json_members(_span('"command": "uvx", "args": ["engrava-mcp"]', approved)) == approved
    with pytest.raises(ValueError, match="duplicate key 'command'"):
        json_members(_span('"command": "x", "command": "uvx", "args": ["engrava-mcp"]', approved))


@pytest.mark.parametrize(
    "text",
    [
        "import engrava, math",
        "import engrava as e",
        "import engrava\nimport os",
        "import engrava; import os",
        "from engrava import open_store",
        "import math",
        "engrava",
    ],
)
def test_the_import_text_is_refused_unless_it_is_exactly_import_engrava(text: str) -> None:
    """A second name, an alias, a second statement and another form are all refused."""
    with pytest.raises(AssertionError):
        require_library_import(text)


def test_exactly_import_engrava_is_accepted() -> None:
    """The one text the install layer may run."""
    assert require_library_import("import engrava") == "import engrava"


def test_a_fence_must_advertise_the_language_its_example_is_parsed_in() -> None:
    """A YAML example fenced as json (or the reverse) is refused before its body is parsed."""
    approved = {"provider": "openai-compatible"}
    wrong_for_yaml = _fence("json", "provider: openai-compatible\n", approved)
    with pytest.raises(AssertionError, match="fenced as 'json', not 'yaml'"):
        yaml_text(wrong_for_yaml)
    wrong_for_json = _fence("yaml", '{"command": "engrava-mcp"}\n', {"command": "engrava-mcp"})
    with pytest.raises(AssertionError, match="fenced as 'yaml', not 'json'"):
        json_fence(wrong_for_json)
    unlabelled = _fence("", '{"command": "engrava-mcp"}\n', {"command": "engrava-mcp"})
    with pytest.raises(AssertionError, match="fenced as '', not 'json'"):
        json_fence(unlabelled)


def test_a_scalar_of_another_type_is_not_the_approved_scalar() -> None:
    """``1`` is not ``true``, ``1.0`` is not ``1`` and ``"1"`` is not ``1``, at any depth."""
    assert same_structure({"journal": {"enabled": True}}, {"journal": {"enabled": True}})
    assert not same_structure({"journal": {"enabled": 1}}, {"journal": {"enabled": True}})
    assert not same_structure([1.0], [1])
    assert not same_structure({"v": "1"}, {"v": 1})
    assert not same_structure({"a": 1}, {"a": 1, "b": 2})
    assert not same_structure([1, 2], [1])


def test_a_yaml_example_with_an_integer_for_the_approved_boolean_fails_before_it_runs() -> None:
    """``enabled: 1`` loads as an int, so the approval comparison refuses it before any launch."""
    approved = {"journal": {"enabled": True}}
    assert yaml_text(_span("journal: {enabled: true}", approved)) == "journal: {enabled: true}"
    with pytest.raises(AssertionError, match="differs from the approved"):
        yaml_text(_span("journal: {enabled: 1}", approved))
    with pytest.raises(AssertionError, match="differ from the approved"):
        json_members(_span('"flag": 1', {"flag": True}))


@pytest.mark.parametrize(
    "fragment",
    [
        "journal:\n  enabled: true\n",
        "{journal: {enabled: true}}\n",
        "{journal: {enabled: true},}\n",
        "{journal: {enabled: true}, # on\n}\n",
        "{journal: {enabled: true}}",
        "journal: {enabled: true}  # on\n",
        'hooks:\n  class: "my_package.hooks.MyHooks"\n',
        "  nested:\n    a: 1\n",
        "- not a mapping\n",
    ],
    ids=[
        "block",
        "flow",
        "flow-trailing-comma",
        "flow-comment",
        "flow-no-newline",
        "comment",
        "quoted",
        "indented",
        "sequence",
    ],
)
def test_the_database_sibling_is_added_to_any_form_of_the_documented_root(
    fragment: str, tmp_path: Path
) -> None:
    """The documented characters stay as written; a non-mapping is refused."""
    if fragment.startswith("-"):
        with pytest.raises(AssertionError, match="not a mapping"):
            yaml_with_database(fragment, tmp_path / "memory.db")
        return
    text = yaml_with_database(fragment, tmp_path / "memory.db")
    loaded = load_yaml(text)
    assert loaded["database"] == {"path": str(tmp_path / "memory.db")}
    assert set(loaded) - {"database"} == set(load_yaml(fragment))
    with pytest.raises(AssertionError, match="collides"):
        yaml_with_database("database: {path: x}\n", tmp_path / "memory.db")


@pytest.mark.parametrize(
    ("ref", "kept"),
    [("R2", 'class: "my_package.hooks.MyHooks"'), ("I14", "journal: {enabled: true}")],
)
def test_the_documented_fragments_reach_the_server_as_written(
    ref: str, kept: str, tmp_path: Path
) -> None:
    """R2 keeps its quotes and I14 its flow mapping, with the sibling added after them."""
    found = example(ref)
    fragment = found.fence_body if found.item.kind == "fence" else found.text
    text = yaml_with_database(fragment, tmp_path / "memory.db")
    assert kept in text
    assert text.startswith(fragment.rstrip("\n"))


def test_a_comment_belongs_to_the_value_it_directly_follows() -> None:
    """The comment of ``embeddings.provider`` follows that value, whatever else the line holds."""
    text = "embeddings:\n  provider: a  # or: b, c\n  model: m\n  # or: not here\n  key: k # note\n"
    assert comment_after_value(text, ("embeddings", "provider")) == "or: b, c"
    assert comment_after_value(text, ("embeddings", "model")) == ""
    assert comment_after_value(text, ("embeddings", "key")) == "note"
    moved = "embeddings:\n  provider: a\n  model: m  # or: b, c\n"
    assert comment_after_value(moved, ("embeddings", "provider")) == ""
    with pytest.raises(AssertionError, match="not exactly once"):
        comment_after_value(text, ("embeddings", "absent"))


def test_a_comment_after_a_later_member_of_a_flow_mapping_is_not_the_providers() -> None:
    """On one line of a flow mapping the comment belongs to the member right before it."""
    one_line = (
        "embeddings: {provider: openai-compatible, model: text-embedding-3-small, "
        "# or: ollama, huggingface\n  }\n"
    )
    assert comment_after_value(one_line, ("embeddings", "provider")) == ""
    assert comment_after_value(one_line, ("embeddings", "model")) == "or: ollama, huggingface"
    after_provider = (
        "embeddings: {provider: openai-compatible, # or: ollama, huggingface\n  model: m}\n"
    )
    assert (
        comment_after_value(after_provider, ("embeddings", "provider")) == "or: ollama, huggingface"
    )
    assert comment_after_value(after_provider, ("embeddings", "model")) == ""
    quoted = 'embeddings:\n  provider: "openai-compatible" # or: ollama\n'
    assert comment_after_value(quoted, ("embeddings", "provider")) == "or: ollama"
