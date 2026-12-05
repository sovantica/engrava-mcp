"""Passes a text argument to its tool as the caller sent it.

The MCP SDK reads every string argument whose declared type is not exactly ``str`` as
possibly JSON, so a client that sends a list or an object as JSON text still works.
An argument declared ``str | None``, or ``str`` with constraints and ``None``, counts as
"not exactly ``str``", so a string such as ``{"exit_code": 0}`` or ``[1, 2]`` was parsed
into a dict or a list and then refused as not being text, and the text ``null`` became
a missing value.  For an argument that is text, the string the caller sent is the value.

:class:`TextPassingMetadata` takes the place of the SDK's argument metadata for a tool and
changes nothing but that: an argument whose type is ``str`` or ``str | None`` (once
``Annotated`` metadata is removed) keeps its string, and every other argument is parsed as
the SDK parses it.  A JSON ``null`` is not a string, so it keeps its meaning.
"""

from __future__ import annotations

import types
import typing
from typing import Any

from mcp.server.mcpserver.utilities.func_metadata import FuncMetadata


def _without_annotated(annotation: object) -> object:
    """Return ``annotation`` with any outer ``Annotated`` metadata removed."""
    while typing.get_origin(annotation) is typing.Annotated:
        annotation = typing.get_args(annotation)[0]
    return annotation


def is_text_annotation(annotation: object) -> bool:
    """Say whether an argument's declared type is text: ``str`` or ``str | None``.

    ``Annotated`` metadata is ignored wherever it appears, so ``Annotated[str, ...]`` and
    ``Annotated[str, ...] | None`` are text.  Any other union, a list, a mapping, an enum
    and every other type are not.

    Args:
        annotation: The type the SDK holds for the argument.

    Returns:
        ``True`` when the type is ``str`` or ``str | None``.

    """
    annotation = _without_annotated(annotation)
    if typing.get_origin(annotation) in {typing.Union, types.UnionType}:
        members = {_without_annotated(member) for member in typing.get_args(annotation)}
        return str in members and members <= {str, type(None)}
    return annotation is str


class TextPassingMetadata(FuncMetadata):
    """The SDK's argument metadata, except that a text argument is not pre-parsed."""

    def pre_parse_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Pre-parse as the SDK does, then restore each text argument to what was sent.

        Args:
            data: The raw arguments of the call.

        Returns:
            The SDK's pre-parsed arguments, with every string sent for a text argument
            unchanged.

        """
        parsed = super().pre_parse_json(data)
        text_names: set[str] = set()
        for name, info in self.arg_model.model_fields.items():
            if is_text_annotation(info.annotation):
                text_names.add(name)
                if info.alias:
                    text_names.add(info.alias)
        for key, value in data.items():
            if key in text_names and isinstance(value, str):
                parsed[key] = value
        return parsed

    @classmethod
    def of(cls, metadata: FuncMetadata) -> TextPassingMetadata:
        """Build this metadata from the SDK's, with every field carried over.

        Args:
            metadata: The metadata the SDK built for a tool.

        Returns:
            The same metadata with the text rule added.

        """
        return cls(**{name: getattr(metadata, name) for name in FuncMetadata.model_fields})
