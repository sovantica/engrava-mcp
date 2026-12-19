"""Metadata, scope and provenance filters for the thought and edge reads.

Every filter here is compiled into engrava's typed :class:`~engrava.MetadataFilter`
and handed to the store call, which applies it in SQL before ranking, ordering and
paging.  Nothing here filters a result after the store returns it.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from engrava import FieldOp, FieldPredicate, InvalidFilterError, MetadataFilter
from engrava.domain.models.filters import MAX_PREDICATE_COUNT
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp.constants import (
    DEFAULT_SCOPE_LITERAL,
    METADATA_FIELD_NAME_PATTERN,
    METADATA_PATH_PATTERN,
    SCOPE_METADATA_KEY,
    SCOPE_NAME_PATTERN,
    SCOPE_NAME_RULE,
)
from engrava_mcp.errors import _ScopesArgumentError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from engrava.domain.models.thought import MetadataValue

    from engrava_mcp.constants import JsonScalar, ProvenanceFilter

#: The JSON path of a thought's scope inside its metadata.
_SCOPE_PATH = f"$.{SCOPE_METADATA_KEY}"

#: The scope name grammar as a compiled pattern, for the resource URI and prompt
#: argument, which arrive as text and never pass the tool schema.
_SCOPE_NAME = re.compile(SCOPE_NAME_PATTERN)

#: What a metadata nested too deeply to check is refused with.  The check walks one level at a
#: time, so a mapping deeper than the interpreter's recursion limit cannot be walked at all, and
#: no path names the level where it stopped.
_METADATA_TOO_DEEP = "metadata is nested too deeply to be checked. Nothing was changed."


def _metadata_error(path: str, rule: str) -> ToolError:
    """Build the refusal for one value or key of a thought's ``metadata``.

    Args:
        path: The dotted path of the offending key or value, from the top level.
        rule: What is wrong with it, as one clause.

    Returns:
        The curated error naming the argument and the path.

    """
    return ToolError(f"metadata at {path!r} {rule}. Nothing was changed.")


def validated_thought_metadata(metadata: Mapping[str, object]) -> dict[str, MetadataValue]:
    """Check a thought ``metadata`` this server can store and filter on, and copy it.

    At every level a key is a simple field name and a value is a JSON scalar or an
    object of the same shape; an array is refused, as engrava refuses it.  The
    top-level key ``scope`` is refused, because the ``scope`` argument sets it and
    ``update_thought`` keeps it.  The schema publishes the top level; this checks
    every level, so a nested key or array is refused with the dotted path that
    names it.

    Args:
        metadata: The ``metadata`` argument of ``store_thought`` or ``update_thought``.

    Returns:
        A copy of the mapping, typed as engrava's metadata model takes it.

    Raises:
        ToolError: Naming the dotted path of the first key or value that breaks a
            rule, or saying that the metadata is nested too deeply to be checked;
            nothing is written.

    """
    if SCOPE_METADATA_KEY in metadata:
        msg = (
            "metadata cannot hold the key 'scope'. Set a thought's scope with the scope "
            "argument of store_thought; update_thought keeps the scope the thought has. "
            "Nothing was changed."
        )
        raise ToolError(msg)
    try:
        return _checked_level(metadata, "")
    except RecursionError:
        # A JSON string argument is parsed by the SDK before the schema applies, so it can
        # nest deeper than a request body can, and deeper than the walk below can follow.
        raise ToolError(_METADATA_TOO_DEEP) from None


def _checked_level(level: Mapping[str, object], prefix: str) -> dict[str, MetadataValue]:
    """Check one level of a thought's metadata, and every level below it, and copy it.

    Args:
        level: The mapping at this level.
        prefix: The dotted path of this level, ending in a dot, or empty at the top.

    Returns:
        A copy of the level.

    Raises:
        ToolError: Naming the dotted path of the first key or value that breaks a rule.

    """
    checked: dict[str, MetadataValue] = {}
    for key, value in level.items():
        path = f"{prefix}{key}"
        if not METADATA_FIELD_NAME_PATTERN.fullmatch(key):
            raise _metadata_error(path, "is not a field name: use letters, digits and underscores")
        if isinstance(value, dict):
            checked[key] = _checked_level(value, f"{path}.")
        elif isinstance(value, list):
            raise _metadata_error(path, "is a list, and metadata does not take lists")
        elif isinstance(value, float) and not math.isfinite(value):
            raise _metadata_error(path, "is not a finite number")
        elif value is None or isinstance(value, str | int | float):
            checked[key] = value
        else:
            raise _metadata_error(path, "is not text, a number, true, false, null or an object")
    return checked


def scope_predicate(scopes: Sequence[str | None]) -> FieldPredicate:
    """Compile a list of scopes into the one predicate that selects them.

    The items are one membership test over the scope path: a name selects the
    thoughts of that scope, and ``None`` the default scope, which engrava folds
    into ``IS NULL`` so that an absent key and a ``null`` both match.  A stored
    scope outside the grammar matches no item.

    Args:
        scopes: Scope names, with ``None`` standing for the default scope.

    Returns:
        The membership predicate.

    """
    return FieldPredicate(_SCOPE_PATH, FieldOp.IN, tuple(scopes))


def _refuse_path(argument: str, path: str) -> ToolError:
    """Build the refusal for a filter path this server does not accept.

    Args:
        argument: The filter argument that carries the path.
        path: The offending path.

    Returns:
        The curated error naming the argument and the path.

    """
    if path.split(".", 1)[0] == SCOPE_METADATA_KEY:
        return ToolError(
            f"{argument} cannot filter on scope, at {path!r}: use the scopes argument."
        )
    return ToolError(
        f"{argument} has a path that is not a field name or a dotted path of field names, "
        f"at {path!r}. Use letters, digits and underscores, joined by dots."
    )


def value_refusal(argument: str, path: str) -> ToolError:
    """Build the refusal for a filter value engrava does not accept.

    Args:
        argument: The filter argument that carries the value.
        path: The field path the value was given for.

    Returns:
        The curated error naming the argument and the path.

    """
    return ToolError(
        f"{argument} has a value that is not accepted, at {path!r}: a whole number must "
        "fit in 64 bits and a number must be finite."
    )


def _predicate(
    argument: str, path: str, op: FieldOp, value: JsonScalar | Sequence[JsonScalar]
) -> FieldPredicate:
    """Build one metadata predicate, refusing a path or value engrava does not accept.

    Args:
        argument: The filter argument the predicate comes from.
        path: The dotted field path, as the caller wrote it.
        op: The operator.
        value: The required value, or the allowed values.

    Returns:
        The predicate over ``$.<path>``.

    Raises:
        ToolError: Naming the argument and the path, when the path is not a field
            path, starts with ``scope``, or the value is one engrava refuses (an
            integer outside SQLite's range, a number that is not finite).

    """
    if not METADATA_PATH_PATTERN.fullmatch(path) or path.split(".", 1)[0] == SCOPE_METADATA_KEY:
        raise _refuse_path(argument, path)
    try:
        return FieldPredicate(f"$.{path}", op, value)
    except InvalidFilterError as exc:
        raise value_refusal(argument, path) from exc


def thought_filter(
    scopes: Sequence[str | None] | None,
    metadata_equals: Mapping[str, JsonScalar] | None,
    metadata_in: Mapping[str, Sequence[JsonScalar]] | None,
) -> MetadataFilter | None:
    """Compile the scope and metadata arguments of a thought read into one filter.

    The scope predicate and every ``metadata_equals`` and ``metadata_in`` entry are
    joined with ``AND``, as one :class:`~engrava.MetadataFilter` that engrava applies
    inside its query.

    Args:
        scopes: The scopes to read, ``None`` for every scope.
        metadata_equals: Field path to the value it must equal.
        metadata_in: Field path to the values it may equal; an empty list matches
            nothing.

    Returns:
        The filter, or ``None`` when no argument narrows anything.

    Raises:
        ToolError: Naming the argument and the path, for a path or value that is
            refused, or when the entries together exceed engrava's predicate cap.

    """
    predicates: list[FieldPredicate] = []
    if scopes is not None:
        predicates.append(scope_predicate(scopes))
    for path, value in (metadata_equals or {}).items():
        predicates.append(_predicate("metadata_equals", path, FieldOp.EQ, value))
    for path, values in (metadata_in or {}).items():
        predicates.append(_predicate("metadata_in", path, FieldOp.IN, tuple(values)))
    if not predicates:
        return None
    try:
        return MetadataFilter(predicates)
    except InvalidFilterError as exc:
        msg = (
            "metadata_equals and metadata_in together have too many entries: at most "
            f"{MAX_PREDICATE_COUNT} are accepted in all, and scopes counts as one of them."
        )
        raise ToolError(msg) from exc


def provenance_filter_of(provenance: ProvenanceFilter) -> MetadataFilter:
    """Compile a ``provenance_filter`` into a filter over the provenance record.

    Args:
        provenance: The validated argument; at least one identity was given.

    Returns:
        A filter that requires each given identity to equal the recorded one.

    """
    predicates = [
        FieldPredicate(f"$.{name}", FieldOp.EQ, getattr(provenance, name))
        for name in ("session_id", "actor_id")
        if name in provenance.model_fields_set
    ]
    return MetadataFilter(predicates)


def parse_scope_list(text: str) -> list[str | None]:
    """Read the scopes a resource URI or a prompt argument names.

    The text is one or more entries separated by commas, each a scope name or the
    literal ``_default`` for the default scope.  A URI carries no JSON ``null``, and
    ``_default`` cannot be a scope name, because a name starts with a letter or a digit.

    Args:
        text: The ``{scopes}`` part of ``engrava://recent/{scopes}``, or the
            ``scopes`` argument of ``summarize_recent_memory``.

    Returns:
        The scopes in the order written, ``None`` for the default scope.

    Raises:
        _ScopesArgumentError: If an entry is empty, or is neither a scope name nor
            ``_default``.  It is both a protocol error and a tool error, so a
            resource or a prompt reports it cleanly.

    """
    scopes: list[str | None] = []
    for entry in text.split(","):
        if entry == DEFAULT_SCOPE_LITERAL:
            scopes.append(None)
        elif entry == "":
            msg = (
                "scopes has an empty entry. Write scope names separated by commas, and "
                f"{DEFAULT_SCOPE_LITERAL} for the default scope."
            )
            raise _ScopesArgumentError(msg)
        elif _SCOPE_NAME.fullmatch(entry):
            scopes.append(entry)
        else:
            msg = (
                "scopes has an entry that is neither a scope name nor "
                f"{DEFAULT_SCOPE_LITERAL}. A scope name is {SCOPE_NAME_RULE}."
            )
            raise _ScopesArgumentError(msg)
    return scopes
