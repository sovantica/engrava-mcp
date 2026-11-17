"""Derive one refused value per rule class from every tool's published input schema.

The cases are not listed by hand.  Each tool's ``tools/list`` schema is read, and
for every argument one value is produced for each rule class that argument's
schema has: a wrong type, a value below or above a bound, a string too short or
too long, a pattern miss, a value outside an enum, a bad or nested metadata
entry, and a missing required argument.  An argument or constraint added later
is therefore swept without an edit here, and the sweep's own floor is pinned by
the test that uses it.

Every string a case sends carries the marker :data:`SECRET` where its constraint
allows (an empty string, a whitespace string and an enum-free number cannot), so a
test can assert that a refusal never repeats what the caller sent.  Each case also
carries the exact sentence its refusal must be, derived here from the schema.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from typing import TYPE_CHECKING, Any
from unittest import mock

from engrava.domain.scope import SCOPE_GRAMMAR
from mcp.types import TextContent

from engrava_mcp import build_server
from engrava_mcp.server import READ_ONLY_ENV_VAR
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp import Client

#: Part of every string value (and every metadata key) a case sends.
SECRET = "zq"  # noqa: S105 -- a marker for caller data in tests, not a credential

#: Stands for "leave this argument out of the call".
MISSING = object()


@dataclasses.dataclass(frozen=True)
class Case:
    """One refused call: which tool, which argument, which rule, which value."""

    tool: str
    argument: str
    rule: str
    value: Any
    arguments: dict[str, Any]
    expected: str
    """The sentence the refusal must be, after the tool prefix."""

    @property
    def call(self) -> dict[str, Any]:
        """The full argument object of the call."""
        call = dict(self.arguments)
        if self.value is MISSING:
            call.pop(self.argument, None)
        else:
            call[self.argument] = self.value
        return call


def _resolve(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Follow a ``$ref`` to the definition it names."""
    if "$ref" in schema:
        return defs[schema["$ref"].split("/")[-1]]
    return schema


def _leaf(schema: dict[str, Any], defs: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return the non-null branch of an argument schema and whether null is allowed."""
    branches = schema.get("anyOf", [schema])
    nullable = any(branch.get("type") == "null" for branch in branches)
    leaves = [_resolve(b, defs) for b in branches if b.get("type") != "null"]
    return leaves[0], nullable


def _valid(leaf: dict[str, Any]) -> Any:  # noqa: ANN401 -- a JSON value of any type
    """Return a value the leaf schema accepts, for filling a required argument."""
    if "enum" in leaf:
        return leaf["enum"][0]
    return "x"


#: The sentence a refusal of each kind of value must be, written from the schema
#: and not from the server's own code, so the two can disagree.
#: What a scope name is, in the words a refusal says it.  The grammar itself is engrava's
#: (``SCOPE_GRAMMAR``), so a server whose own copy drifts is not recognised here and its
#: refusal is the wrong sentence.
_SCOPE_RULE = (
    "1 to 64 characters of lowercase letters, digits and the characters _ . : -, "
    "starting with a letter or a digit"
)

#: The key rule of a metadata filter, as the schema publishes it, and the sentence for it.
_PATH_KEY_PATTERN = r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$"

_WHOLE_NUMBER = "a whole number, not true, false or text"
_NUMBER = "a number, not true, false or text"
_SCALARS = "text, a number, true, false or null"
_SCALARS_OR_OBJECT = "text, a number, true, false, null or an object"


def _listing(values: list[Any]) -> str:
    """Say a list of allowed values as ``'A', 'B' or 'C'``."""
    quoted = [f"'{value}'" for value in values]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} or {quoted[-1]}"


def _characters(count: int) -> str:
    """Say a character count with its unit."""
    return f"{count} character" if count == 1 else f"{count} characters"


def _numeric_rules(argument: str, leaf: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """Return a refused value and its sentence per rule class of an integer or number schema."""
    integer = leaf["type"] == "integer"
    step = 1 if integer else 0.5
    kind = _WHOLE_NUMBER if integer else _NUMBER
    wrong = f"{argument} must be {kind}."
    out: list[tuple[str, Any, str]] = [
        ("wrong type: text", f"{SECRET}-text", wrong),
        ("wrong type: boolean", True, wrong),
    ]
    if integer:
        out.append(("wrong type: fractional number", 2.5, wrong))
    if "minimum" in leaf:
        out.append(
            (
                "below the minimum",
                leaf["minimum"] - step,
                f"{argument} must be at least {leaf['minimum']}.",
            )
        )
    if "maximum" in leaf:
        out.append(
            (
                "above the maximum",
                leaf["maximum"] + step,
                f"{argument} must be at most {leaf['maximum']}.",
            )
        )
    return out


def _string_rules(argument: str, leaf: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """Return a refused value and its sentence per rule class of a string schema."""
    if "enum" in leaf:
        allowed = f"{argument} must be {_listing(leaf['enum'])}."
        return [
            ("wrong type: number", 5, allowed),
            ("outside the enum", f"{SECRET}-NOPE", allowed),
        ]
    out: list[tuple[str, Any, str]] = [("wrong type: number", 5, f"{argument} must be text.")]
    if "minLength" in leaf:
        count = leaf["minLength"]
        out.append(
            ("too short", "x" * (count - 1), f"{argument} must have at least {_characters(count)}.")
        )
    if "maxLength" in leaf:
        count = leaf["maxLength"]
        long = SECRET + "x" * (count + 1 - len(SECRET))
        out.append(("too long", long, f"{argument} must have at most {_characters(count)}."))
    if leaf.get("pattern") == SCOPE_GRAMMAR:
        out.append(
            ("pattern miss", f"{SECRET} NOPE", f"{argument} must be a name of {_SCOPE_RULE}.")
        )
    elif "pattern" in leaf:
        out.append(
            ("pattern miss", " \t ", f"{argument} must contain a character other than whitespace.")
        )
    return out


def _array_rules(
    argument: str, leaf: dict[str, Any], defs: dict[str, Any]
) -> list[tuple[str, Any, str]]:
    """Return a refused value and its sentence per rule class of an array schema."""
    out: list[tuple[str, Any, str]] = [
        ("wrong type: text", f"{SECRET}-text", f"{argument} must be a list.")
    ]
    item = _resolve(leaf.get("items", {}), defs)
    allowed = item.get("enum", [item["const"]] if "const" in item else [])
    if allowed:
        out.append(
            (
                "outside the allowed values",
                [f"{SECRET}-NOPE"],
                f"{argument} may only contain {_listing(allowed)}.",
            )
        )
    if "minItems" in leaf:
        count = leaf["minItems"]
        unit = "item" if count == 1 else "items"
        out.append(("empty list", [], f"{argument} must list at least {count} {unit}."))
    if "maxItems" in leaf:
        count = leaf["maxItems"]
        unit = "item" if count == 1 else "items"
        out.append(
            (
                "too many items",
                [_valid(item)] * (count + 1),
                f"{argument} must list at most {count} {unit}.",
            )
        )
    if item.get("pattern") == _PATH_KEY_PATTERN:
        sentence = (
            f"Each item in {argument} must be a field name or a dotted path of field names, "
            "using letters, digits and underscores."
        )
        out.append(("item pattern miss", [f"{SECRET} NOPE"], sentence))
        out.append(("item wrong type", [5], sentence))
    branches = [_resolve(branch, defs) for branch in item.get("anyOf", [])]
    if any(branch.get("pattern") == SCOPE_GRAMMAR for branch in branches):
        sentence = f"Each item in {argument} must be null or a name of {_SCOPE_RULE}."
        out.append(("item pattern miss", [f"{SECRET} NOPE"], sentence))
        out.append(("item wrong type", [5], sentence))
    return out


def _key_rule(argument: str, leaf: dict[str, Any]) -> str:
    """Return the sentence for a key that breaks the key rule the schema publishes."""
    if leaf["propertyNames"]["pattern"] == _PATH_KEY_PATTERN:
        return (
            f"A key in {argument} must be a field name or a dotted path of field names, "
            "using letters, digits and underscores."
        )
    return f"A key in {argument} may use letters, digits and underscores only."


def _closed_object_rules(argument: str, leaf: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """Return the cases of an object with a fixed set of keys and at least one required."""
    names = list(leaf["properties"])
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"
    return [
        ("wrong type: number", 5, f"{argument} must be an object."),
        ("empty object", {}, f"{argument} must give {listed}, at least one."),
        ("unknown key", {f"{SECRET}_k": "x"}, f"{argument} may only contain {listed}."),
        ("non-string value", {names[0]: 5}, f"{names[0]} in {argument} must be text."),
        ("null value", {names[0]: None}, f"{names[0]} in {argument} must be text."),
    ]


def _object_rules(
    argument: str, leaf: dict[str, Any], defs: dict[str, Any]
) -> list[tuple[str, Any, str]]:
    """Return a refused value and its sentence per rule class of a metadata-shaped object."""
    if leaf.get("additionalProperties") is False and "properties" in leaf:
        return _closed_object_rules(argument, leaf)
    out: list[tuple[str, Any, str]] = [("wrong type: number", 5, f"{argument} must be an object.")]
    key_rule = _key_rule(argument, leaf) if "propertyNames" in leaf else ""
    if "propertyNames" in leaf:
        out.append(("bad key", {f"{SECRET}.bad key": 1}, key_rule))
    values = _resolve(leaf.get("additionalProperties", {}), defs)
    if values.get("type") == "array":
        in_list = f"Each value in {argument} must be a list of items that are {_SCALARS}."
        out.append(("value is not a list", {f"{SECRET}_k": f"{SECRET}-text"}, in_list))
        out.append(("nested list item", {f"{SECRET}_k": [{f"{SECRET}_n": 1}]}, in_list))
        return out
    if any(branch.get("type") == "object" for branch in values.get("anyOf", [])):
        # An object is a legal value here, so an array is the value the schema refuses.
        value_rule = f"A value in {argument} must be {_SCALARS_OR_OBJECT}."
        out.append(("array value", {f"{SECRET}_k": [1]}, value_rule))
        return out
    value_rule = f"A value in {argument} must be {_SCALARS}."
    out.append(("nested value", {f"{SECRET}_k": {f"{SECRET}_n": 1}}, value_rule))
    dotted = {f"{SECRET}.secret.token": {SECRET: 1}}
    dotted_is_a_valid_key = "propertyNames" in leaf and leaf["propertyNames"]["pattern"] == (
        _PATH_KEY_PATTERN
    )
    out.append(
        (
            "nested value, dotted key",
            dotted,
            key_rule if "propertyNames" in leaf and not dotted_is_a_valid_key else value_rule,
        )
    )
    return out


def _type_sentence(argument: str, leaf: dict[str, Any]) -> str:
    """Return the sentence for a null sent where the leaf's own type is required."""
    kind = leaf.get("type")
    if "enum" in leaf:
        return f"{argument} must be {_listing(leaf['enum'])}."
    return {
        "integer": f"{argument} must be {_WHOLE_NUMBER}.",
        "number": f"{argument} must be {_NUMBER}.",
        "boolean": f"{argument} must be true or false.",
        "string": f"{argument} must be text.",
        "array": f"{argument} must be a list.",
        "object": f"{argument} must be an object.",
    }[kind]


def _cases_for(
    tool: str, argument: str, schema: dict[str, Any], defs: dict[str, Any], base: dict[str, Any]
) -> list[Case]:
    """Derive the cases for one argument."""
    leaf, nullable = _leaf(schema, defs)
    kind = leaf.get("type")
    out: list[tuple[str, Any, str]] = []
    if kind in {"integer", "number"}:
        out = _numeric_rules(argument, leaf)
    elif kind == "boolean":
        wrong = f"{argument} must be true or false."
        out = [("wrong type: text", f"{SECRET}-text", wrong), ("wrong type: number", 1, wrong)]
    elif kind == "string":
        out = _string_rules(argument, leaf)
    elif kind == "array":
        out = _array_rules(argument, leaf, defs)
    elif kind == "object":
        out = _object_rules(argument, leaf, defs)
    if not nullable:
        out.append(("wrong type: null", None, _type_sentence(argument, leaf)))
    cases = [Case(tool, argument, rule, value, base, sentence) for rule, value, sentence in out]
    if argument in base:
        cases.append(
            Case(tool, argument, "missing required", MISSING, base, f"{argument} is required.")
        )
    return cases


def derive_cases(tools: list[Any]) -> list[Case]:
    """Derive every case from a ``tools/list`` result.

    Args:
        tools: The tools a server lists, each with ``name`` and ``input_schema``.

    Returns:
        One case per rule class of every argument of every tool.

    """
    cases: list[Case] = []
    for tool in tools:
        schema = tool.input_schema
        defs = schema.get("$defs", {})
        required = set(schema.get("required", []))
        base = {
            name: _valid(_leaf(schema["properties"][name], defs)[0]) for name in sorted(required)
        }
        for argument, prop in schema["properties"].items():
            cases.extend(_cases_for(tool.name, argument, prop, defs, base))
    return cases


@contextlib.asynccontextmanager
async def client_for(*, read_only: bool) -> AsyncIterator[Client]:
    """Connect a client to a freshly built server in the requested mode.

    The caller sets ``ENGRAVA_DB_PATH``; this sets the mode for the duration of
    the call and restores the environment after.  In read-only mode a store must
    exist to be opened, so one is first created by a read-write server.
    """
    with mock.patch.dict(os.environ):
        os.environ.pop(READ_ONLY_ENV_VAR, None)
        if read_only:
            async with connect_client(build_server()):
                pass
            os.environ[READ_ONLY_ENV_VAR] = "true"
        async with connect_client(build_server()) as client:
            yield client


async def sweep_cases(*, read_only: bool) -> list[Case]:
    """Derive the cases for the tools a server advertises in the requested mode."""
    async with client_for(read_only=read_only) as client:
        return derive_cases((await client.list_tools()).tools)


async def run_sweep(*, read_only: bool) -> list[tuple[Case, bool, str]]:
    """Send every derived case to a freshly built server and collect the answers.

    Args:
        read_only: Whether the server under test runs in read-only mode.

    Returns:
        ``(case, is_error, text)`` for every case, in derivation order.

    """
    rows: list[tuple[Case, bool, str]] = []
    async with client_for(read_only=read_only) as client:
        for case in derive_cases((await client.list_tools()).tools):
            result = await client.call_tool(case.tool, case.call)
            block = result.content[0]
            text = block.text if isinstance(block, TextContent) else ""
            rows.append((case, result.is_error, text))
    return rows
