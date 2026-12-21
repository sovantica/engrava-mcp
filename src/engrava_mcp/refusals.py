"""Says a schema refusal in this server's own words.

The MCP SDK checks every argument against the tool's input schema before the
tool runs, and when a value fails it answers in the validation library's
wording: a model name, a bracketed error type, the rejected value, and a link.
That tells a client nothing about what to change, and it repeats the caller's
own data.  This module replaces that answer with one sentence per failing
argument that names the argument and the rule, taken from the schema, and
nothing else: no value, no library name, no link.

A metadata key is the caller's data, so a sentence about one says "a key in
metadata" and never the key itself.  The same text is what the SDK writes to
its log for a refused call, so the log carries no caller key or value either.

Two refusals of the collapse arguments of ``search_memory`` are built here too,
because the schema cannot state them: a path that starts with ``scope``, and a
depth sent without a key.

A tool refuses an argument it does not declare, where the SDK would drop it and run
the call without it: :class:`CuratedMCPServer` closes each tool's argument model, so
the input schema publishes ``additionalProperties: false`` and the call is refused
from the same model, naming the arguments the tool does take.
"""

from __future__ import annotations

import dataclasses
import inspect
import types
import typing
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.server.mcpserver.utilities.context_injection import find_context_parameter
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS
from pydantic import ConfigDict, ValidationError, validate_call

from engrava_mcp.constants import (
    METADATA_PATH_PATTERN,
    SCOPE_NAME_PATTERN,
    SCOPE_NAME_RULE,
    EmptyProvenanceFilterError,
    ProvenanceFilter,
    WireIntegerError,
)
from engrava_mcp.text_arguments import TextPassingMetadata

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mcp.server.mcpserver.context import Context
    from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase
    from mcp.types import (
        CallToolResult,
        GetPromptResult,
        Icon,
        InputRequiredResult,
        ToolAnnotations,
    )

#: What a tool's integer argument accepts, as the reader of a refusal needs it.
_TOOL_WHOLE_NUMBER = "a whole number, not true, false or text"

#: What a prompt's integer argument accepts.  A prompt argument always arrives as
#: text, so "not text" would be wrong: a numeric string is read as the number.
_PROMPT_WHOLE_NUMBER = "a whole number"

#: What is said of arguments a tool or prompt does not declare; they are the
#: caller's own names, so the sentence names none of them.
_TOOL_UNDECLARED = "Only the arguments this tool lists are accepted."
_PROMPT_UNDECLARED = "Only the arguments this prompt lists are accepted."

#: What is said after :data:`_TOOL_UNDECLARED` for a tool that declares no argument.
_TOOL_TAKES_NONE = "This tool takes no arguments."

#: What a tool's number argument accepts.
_NUMBER = "a number, not true, false or text"

#: What a metadata value may be.
_SCALAR = "text, a number, true, false or null"

#: The error types a wrong kind of value for a whole number, a number or a
#: boolean produces.
_INTEGER_TYPES = frozenset({"wire_integer", "int_type", "int_from_float", "int_parsing"})
_NUMBER_TYPES = frozenset({"float_type"})
_BOOLEAN_TYPES = frozenset({"bool_type"})

#: The member names a union of JSON scalars reports under a failing value, and
#: the error types it reports with them.
_SCALAR_MEMBERS = frozenset({"str", "int", "float", "bool"})
_SCALAR_TYPES = frozenset({"string_type", "int_type", "float_type", "bool_type"})

#: How deep a failing metadata value is: the argument, the key, the union member.
_SCALAR_DEPTH = 3

#: What a metadata value on a thought may be: the scalars, or an object of the same shape.
_SCALAR_OR_OBJECT = "text, a number, true, false, null or an object"

#: The argument that is an object with a closed set of keys, and the model that names them.
_CLOSED_OBJECTS = {"provenance_filter": ProvenanceFilter}

#: What this says about an error type it has no sentence for.
_UNMAPPED = "{argument} does not match this tool's input schema."

#: The list arguments whose items are metadata paths, and what an item must be.
_PATH_LIST_ARGUMENTS = frozenset({"collapse_key"})
_PATH_LIST_ITEM = (
    "a field name or a dotted path of field names, using letters, digits and underscores"
)


@dataclasses.dataclass(frozen=True)
class _Failure:
    """One failing check, reduced to what a sentence is built from.

    The rejected value is deliberately not kept, so no sentence can repeat it.
    """

    kind: str
    location: tuple[int | str, ...]
    context: dict[str, Any]

    @property
    def argument(self) -> str:
        """The name of the top-level argument that failed."""
        return str(self.location[0]) if self.location else "The input"


def _failures(error: ValidationError) -> list[_Failure]:
    """Reduce a validation error to its failing checks, in the order found."""
    failures = []
    for detail in error.errors(include_url=False, include_input=False):
        context = dict(detail.get("ctx", {}))
        kind = detail["type"]
        if kind == "value_error" and isinstance(context.get("error"), WireIntegerError):
            kind = "wire_integer"
        if kind == "value_error" and isinstance(context.get("error"), EmptyProvenanceFilterError):
            kind = "empty_provenance_filter"
        failures.append(_Failure(kind, tuple(detail["loc"]), context))
    return failures


def collapse_scope_refusal(path: str) -> ToolError:
    """Build the refusal for a ``collapse_key`` path that starts with ``scope``.

    The schema accepts the path, because it is a field path.  It is refused here
    for a reason of its own: a thought in the default scope has no ``scope`` key,
    so every one of them would be a unit of its own while the named scopes
    collapsed.

    Args:
        path: The offending path.

    Returns:
        The curated error naming the argument and the path.

    """
    return ToolError(
        f"collapse_key cannot group by scope, at {path!r}: a thought in the default scope "
        "has no scope key, so each of them would be a unit of its own while the named "
        "scopes collapsed. Use the scopes argument to choose scopes, or group by another "
        "metadata path. Nothing was searched."
    )


def collapse_depth_refusal() -> ToolError:
    """Build the refusal for ``collapse_max_per_unit`` sent without ``collapse_key``.

    The library ignores such a depth, so a caller that sent one would believe it
    applied.

    Returns:
        The curated error naming both arguments.

    """
    return ToolError(
        "collapse_max_per_unit needs collapse_key: it sets how many rows of a unit are "
        "kept, and without a key there are no units. Send collapse_key too, or leave "
        "collapse_max_per_unit out. Nothing was searched."
    )


def _count(count: int, unit: str) -> str:
    """Return a count with its unit, in the singular for one."""
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"


def _either(names: list[str]) -> str:
    """Say a list of names as ``a``, ``a or b`` or ``a, b or c``."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def _key_sentence(argument: str, pattern: object) -> str:
    """Say the rule a dictionary key of an argument failed, by the pattern it failed."""
    if pattern == METADATA_PATH_PATTERN.pattern:
        return (
            f"A key in {argument} must be a field name or a dotted path of field names, "
            "using letters, digits and underscores."
        )
    return f"A key in {argument} may use letters, digits and underscores only."


def _closed_object_sentence(failure: _Failure) -> str | None:
    """Say a failing check inside an object with a closed set of keys, or ``None``.

    The sentence names the argument and its declared keys, never the key the caller
    sent.  Such an object can fail inside only in two ways: a key it does not declare,
    or a declared key whose value is not text.
    """
    model = _CLOSED_OBJECTS.get(failure.argument)
    if model is None:
        return None
    if failure.kind == "extra_forbidden":
        return f"{failure.argument} may only contain {_either(list(model.model_fields))}."
    return f"{failure.location[-1]} in {failure.argument} must be text."


def _nested_sentence(failure: _Failure, *, objects_allowed: bool) -> str:
    """Say a failing check inside an argument's own structure, never naming a key."""
    argument = failure.argument
    kind = failure.kind
    location = failure.location
    closed = _closed_object_sentence(failure)
    if closed is not None:
        return closed
    if kind == "string_pattern_mismatch" and location[-1] == "[key]":
        return _key_sentence(argument, failure.context.get("pattern"))
    if isinstance(location[-1], int) and kind in {"string_pattern_mismatch", "string_type"}:
        item = (
            _PATH_LIST_ITEM
            if argument in _PATH_LIST_ARGUMENTS
            else f"null or a name of {SCOPE_NAME_RULE}"
        )
        return f"Each item in {argument} must be {item}."
    return _value_sentence(failure, objects_allowed=objects_allowed)


def _value_sentence(failure: _Failure, *, objects_allowed: bool) -> str:
    """Say a failing check on a value inside a metadata mapping, or on a list in it."""
    argument = failure.argument
    kind = failure.kind
    location = failure.location
    in_scalar_union = (
        kind in _SCALAR_TYPES and len(location) >= _SCALAR_DEPTH and location[-1] in _SCALAR_MEMBERS
    )
    if in_scalar_union and not isinstance(location[-2], int):
        allowed = _SCALAR_OR_OBJECT if objects_allowed else _SCALAR
        return f"A value in {argument} must be {allowed}."
    if in_scalar_union or kind == "list_type":
        return f"Each value in {argument} must be a list of items that are {_SCALAR}."
    if kind == "literal_error":
        return f"{argument} may only contain {failure.context.get('expected')}."
    return _UNMAPPED.format(argument=argument)


def _top_level_sentence(failure: _Failure, *, whole_number: str) -> str:
    """Say the rule a check states about a top-level argument."""
    context = failure.context
    shortest = _count(context.get("min_length", 0), "character")
    longest = _count(context.get("max_length", 0), "character")
    pattern_rule = (
        f"must be a name of {SCOPE_NAME_RULE}"
        if context.get("pattern") == SCOPE_NAME_PATTERN
        else "must contain a character other than whitespace"
    )
    rules = {
        "missing": "is required",
        "missing_argument": "is required",
        "string_pattern_mismatch": pattern_rule,
        "too_short": f"must list at least {_count(context.get('min_length', 0), 'item')}",
        "too_long": f"must list at most {_count(context.get('max_length', 0), 'item')}",
        "model_type": "must be an object",
        "empty_provenance_filter": (
            f"must give {_either(list(ProvenanceFilter.model_fields))}, at least one"
        ),
        "string_type": "must be text",
        "dict_type": "must be an object",
        "list_type": "must be a list",
        "greater_than_equal": f"must be at least {context.get('ge')}",
        "less_than_equal": f"must be at most {context.get('le')}",
        "string_too_short": f"must have at least {shortest}",
        "string_too_long": f"must have at most {longest}",
        "enum": f"must be {context.get('expected')}",
        "literal_error": f"must be {context.get('expected')}",
        **dict.fromkeys(_INTEGER_TYPES, f"must be {whole_number}"),
        **dict.fromkeys(_NUMBER_TYPES, f"must be {_NUMBER}"),
        **dict.fromkeys(_BOOLEAN_TYPES, "must be true or false"),
    }
    rule = rules.get(failure.kind)
    if rule is None or (failure.kind == "model_type" and not failure.location):
        return _UNMAPPED.format(argument=failure.argument)
    return f"{failure.argument} {rule}."


def _sentence(failure: _Failure, *, whole_number: str, objects_allowed: bool = False) -> str:
    """Say one failing check as one sentence about its argument.

    The sentence is built from the check's type and its constraint values, never
    from its input or its message, so the rejected value cannot appear in it.
    A type this has no sentence for still names the argument.
    """
    if len(failure.location) > 1:
        return _nested_sentence(failure, objects_allowed=objects_allowed)
    return _top_level_sentence(failure, whole_number=whole_number)


def describe_refusal(
    error: ValidationError,
    *,
    declared: frozenset[str],
    undeclared: str,
    whole_number: str = _TOOL_WHOLE_NUMBER,
) -> str:
    """Say a schema refusal in one sentence per failing argument.

    A sentence names only a declared argument.  A failure located at a name the
    caller made up is the caller's data, so every such failure is told once, in
    the fixed ``undeclared`` sentence, after the sentences for declared arguments.

    Args:
        error: The failure the schema check reported.
        declared: The names of the arguments the tool or prompt declares.
        undeclared: The sentence for arguments the tool or prompt does not declare.
        whole_number: How to say what an integer argument accepts; a prompt's
            differs from a tool's.

    Returns:
        The sentences, each declared argument named once, in the order the
        arguments first failed.  When an argument fails more than one check, the
        first is told.

    """
    first: dict[str, _Failure] = {}
    stray = False
    failures = _failures(error)
    # An object is a member of the union a metadata value is checked against exactly
    # where objects are allowed there, so its failure says which sentence is true.
    objects_allowed = {
        failure.argument
        for failure in failures
        if failure.kind == "dict_type" and len(failure.location) == _SCALAR_DEPTH
    }
    for failure in failures:
        if failure.location and failure.argument not in declared:
            stray = True
        else:
            first.setdefault(failure.argument, failure)
    sentences = [
        _sentence(
            failure,
            whole_number=whole_number,
            objects_allowed=failure.argument in objects_allowed,
        )
        for failure in first.values()
    ]
    return " ".join([*sentences, undeclared] if stray else sentences)


def _tool_undeclared(names: Sequence[str]) -> str:
    """Say that a tool refuses arguments it does not declare, and which it does.

    The names are the tool's own, so they are safe to tell the caller; the caller's
    undeclared names are not echoed.

    Args:
        names: The tool's declared argument names, in the order its schema lists them.

    Returns:
        The fixed sentence, then the tool's argument names, or that it takes none.

    """
    listed = f"This tool's arguments: {', '.join(names)}." if names else _TOOL_TAKES_NONE
    return f"{_TOOL_UNDECLARED} {listed}"


def _refusing_undeclared(model: type[ArgModelBase]) -> type[ArgModelBase]:
    """Return a copy of a tool's argument model that refuses a key it does not declare.

    The SDK's argument model ignores extra keys, so the SDK silently drops an argument
    the tool does not declare and runs the call without it.  The copy inherits every
    field of the original and differs only in forbidding extra keys, which is also what
    makes its JSON schema publish ``additionalProperties: false``.  It keeps the
    original's name, because the schema's title is taken from it.

    Args:
        model: The argument model the SDK built for a tool.

    Returns:
        A subclass of ``model`` that forbids extra keys.

    """

    def body(namespace: dict[str, Any]) -> None:
        namespace["model_config"] = ConfigDict(extra="forbid")
        namespace["__module__"] = model.__module__

    return typing.cast(
        "type[ArgModelBase]", types.new_class(model.__name__, (model,), exec_body=body)
    )


_CallableT = typing.TypeVar("_CallableT", bound="Callable[..., Any]")


class CuratedMCPServer(MCPServer[None]):
    """An MCP server whose schema refusals use :func:`describe_refusal`.

    Only an argument refusal is replaced: a ``ToolError`` whose cause is the
    validation failure of the call's own arguments.  Every other failure,
    including every curated message a tool raises itself, passes through verbatim.  The
    replacement carries no cause, so the SDK logs the curated text, which holds no
    caller key or value, instead of the failing locations, which do.
    """

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Context[None, Any] | None = None,
    ) -> CallToolResult | InputRequiredResult:
        """Call a tool, answering a refused argument in this server's words.

        Args:
            name: The tool to call.
            arguments: The arguments the caller sent.
            context: The request context, if the SDK supplied one.

        Returns:
            What the tool returned.

        Raises:
            ToolError: With a curated sentence per failing argument when the
                arguments fail the tool's input schema; otherwise as the SDK
                raises it.

        """
        try:
            return await super().call_tool(name, arguments, context)
        except UnexpectedToolError:
            raise
        except ToolError as exc:
            if not isinstance(exc.__cause__, ValidationError):
                raise
            names = [
                key
                for tool in await self.list_tools()
                if tool.name == name
                for key in tool.input_schema.get("properties", {})
            ]
            detail = describe_refusal(
                exc.__cause__, declared=frozenset(names), undeclared=_tool_undeclared(names)
            )
            message = f"Error executing tool {name}: {detail}"
            raise ToolError(message) from None

    def add_tool(  # noqa: PLR0917 -- the SDK's own signature
        self,
        fn: Callable[..., Any],
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: dict[str, Any] | None = None,
        structured_output: bool | None = None,  # noqa: FBT001 -- the SDK's own signature
    ) -> None:
        """Register a tool that refuses an undeclared argument and takes text as sent.

        The SDK's registration builds the tool's argument metadata; this replaces it with
        :class:`~engrava_mcp.text_arguments.TextPassingMetadata`, which differs only in
        leaving a text argument as the caller sent it.  The SDK documents that the
        metadata is read on each call, so the replacement takes effect.  The argument
        model in it is replaced by a copy that forbids extra keys, and the schema the SDK
        saved when it registered the tool is built again from that copy, so the schema
        a client reads and the refusal a call meets come from the same model.

        Args:
            fn: The tool function.
            name: The tool's name; defaults to the function's.
            title: The tool's title, passed on unchanged.
            description: The tool's description, passed on unchanged.
            annotations: The tool's annotations, passed on unchanged.
            icons: The tool's icons, passed on unchanged.
            meta: The tool's metadata, passed on unchanged.
            structured_output: Whether the output is structured, passed on unchanged.

        Raises:
            RuntimeError: If the SDK did not register the tool where it is looked for,
                so the rule would silently not apply.

        """
        super().add_tool(
            fn,
            name=name,
            title=title,
            description=description,
            annotations=annotations,
            icons=icons,
            meta=meta,
            structured_output=structured_output,
        )
        tool = self._tool_manager.get_tool(name or fn.__name__)
        if tool is None:
            msg = f"the SDK did not register tool {name or fn.__name__!r}"
            raise RuntimeError(msg)
        metadata = TextPassingMetadata.of(tool.fn_metadata)
        metadata.arg_model = _refusing_undeclared(metadata.arg_model)
        tool.fn_metadata = metadata
        tool.parameters = metadata.arg_model.model_json_schema(by_alias=True)

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- forwarded to the SDK unchanged
        """Build the server; arguments are those of the SDK server."""
        super().__init__(*args, **kwargs)
        self._prompt_checks: dict[str, tuple[Callable[..., None], frozenset[str]]] = {}

    def prompt(
        self,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        icons: list[Icon] | None = None,
        *args: Any,  # noqa: ANN401 -- forwarded to the SDK unchanged
        **kwargs: Any,  # noqa: ANN401 -- forwarded to the SDK unchanged
    ) -> Callable[[_CallableT], _CallableT]:
        """Register a prompt, and remember how its arguments are checked.

        Args:
            name: The prompt's name; the function's name when omitted.
            title: The prompt's title.
            description: The prompt's description.
            icons: The prompt's icons.
            *args: Any further positional argument the installed SDK's ``prompt``
                accepts, passed to the SDK unchanged.
            **kwargs: Any other keyword argument the installed SDK's ``prompt``
                accepts (``meta`` on mcp 2.4), passed to the SDK unchanged; one
                the SDK does not accept is refused by the SDK.

        Returns:
            The SDK's decorator, which also records the prompt's argument check.

        """
        register = super().prompt(name, title, description, icons, *args, **kwargs)

        def record(function: _CallableT) -> _CallableT:
            self._prompt_checks[name or function.__name__] = _argument_check(function)
            return register(function)

        return record

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        context: Context[None, Any] | None = None,
    ) -> GetPromptResult | InputRequiredResult:
        """Render a prompt, answering a refused argument in this server's words.

        The arguments are checked before the prompt renders, by a check built
        from the prompt function's own signature and run the way the SDK runs its
        own (:func:`_argument_check`).  A call that passes is rendered by the SDK
        and whatever it raises, including a validation failure inside the prompt
        or in the conversion of its result, passes as the SDK raises it.

        Args:
            name: The prompt to render.
            arguments: The arguments the caller sent.
            context: The request context, if the SDK supplied one.

        Returns:
            The rendered prompt.

        Raises:
            MCPError: With a curated sentence per failing argument when the
                arguments fail the prompt's signature; otherwise as the SDK
                raises it.

        """
        recorded = self._prompt_checks.get(name)
        if recorded is not None:
            check, declared = recorded
            try:
                check(**(arguments or {}))
            except ValidationError as exc:
                detail = describe_refusal(
                    exc,
                    declared=declared,
                    undeclared=_PROMPT_UNDECLARED,
                    whole_number=_PROMPT_WHOLE_NUMBER,
                )
                raise MCPError(code=INVALID_PARAMS, message=detail) from None
        return await super().get_prompt(name, arguments, context)


def _argument_check(function: Callable[..., Any]) -> tuple[Callable[..., None], frozenset[str]]:
    """Build the check of a prompt's arguments, and the names it declares.

    The SDK parses a prompt's arguments by wrapping the function in pydantic's
    ``validate_call`` with its default configuration.  The check is the same
    wrapper around a stand-in that has the function's signature and resolved
    annotations, minus the context parameter, and does nothing when called, so
    the prompt itself never runs.

    Args:
        function: The prompt function as registered.

    Returns:
        The check, which raises ``ValidationError`` for arguments the SDK's own
        parsing would refuse, and the names of the declared parameters.

    """
    context_name = find_context_parameter(function)
    signature = inspect.signature(function)
    parameters = [p for p in signature.parameters.values() if p.name != context_name]
    hints = {
        key: hint
        for key, hint in typing.get_type_hints(function).items()
        if key not in {context_name, "return"}
    }

    def stand_in(*_args: object, **_kwargs: object) -> None:
        return None

    stand_in.__signature__ = signature.replace(  # type: ignore[attr-defined]  # inspect reads this attribute
        parameters=parameters, return_annotation=inspect.Signature.empty
    )
    stand_in.__annotations__ = hints
    return validate_call(stand_in), frozenset(p.name for p in parameters)
