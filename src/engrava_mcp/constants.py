"""Shared constants, numeric bounds, and simple wire-level type aliases for the server."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, Strict, model_validator

if TYPE_CHECKING:
    from collections.abc import Callable

#: Direction of edge traversal for ``get_edges``.  ``OUT`` follows edges whose
#: source is the given thought, ``IN`` follows edges whose target is it, and
#: ``BOTH`` returns either.  Declaring it as a :data:`~typing.Literal` makes the
#: MCP tool schema enumerate the three accepted values.
EdgeDirection = Literal["IN", "OUT", "BOTH"]


#: A JSON scalar accepted as a metadata filter value on ``list_edges`` and as a
#: metadata value on ``link_thoughts``.  The metadata surface is deliberately
#: kept to plain JSON scalars over the wire: nested objects and the typed filter
#: machinery are never exposed to clients.
JsonScalar = str | int | float | bool | None


#: Default number of results returned by search tools.
DEFAULT_TOP_K = 10


#: Default number of thoughts returned by the ``engrava://recent`` resource.
DEFAULT_RECENT_LIMIT = 10


#: The ordering clause for ``list_memory``, stated once for the tool description
#: and the README.  engrava orders thoughts by descending ``updated_cycle`` and
#: breaks ties by descending ``thought_id``.  Cognitive cycles are a signal the
#: consuming application supplies; an MCP client has none, so every thought this
#: server writes carries cycle 0 and no update advances it.  Its own thoughts are
#: therefore listed by descending ``thought_id``, a random identifier that says
#: nothing about when a thought was written.  The paging sentence names what the
#: guarantee needs: the set only changes through a write, a change, a delete or an
#: expiry, and the expiry filter is evaluated against the clock on every call.
_CYCLE_ORDERING_NOTE = (
    "ordered by highest cognitive cycle first, and thoughts with the same cycle "
    "by descending thought_id. Thoughts written through this server all carry "
    "cycle 0, so they come back in descending thought_id order, which says "
    "nothing about when they were written. Consecutive limit/offset pages "
    "return each matching thought once while no thought is written, changed, "
    "deleted or expires between calls; a thought that expires between two pages "
    "shifts the later ones (include_expired=true removes that case)"
)


#: The ordering clause shared by the ``engrava://recent`` resource and the
#: ``summarize_recent_memory`` prompt (its description and its text), stated once
#: so the two cannot drift apart.  Both list thoughts by the stored ``updated_at``.
#: This server's write tools expose no timestamp, so for writes through this server
#: that is engrava's stamp of the last write or change (another engrava client may
#: store any value); a thought stored again with ``deduplicate`` is returned
#: unchanged and keeps its place.
_RECENT_ORDERING_NOTE = (
    "ordered by when each thought was last written or changed, most recent "
    "first; a thought stored again with deduplicate keeps its place"
)


#: The ordering clause for ``list_edges``, stated once for the tool description and
#: the README.  engrava orders edges by descending ``created_cycle`` and breaks ties
#: by descending ``edge_id``.  Every edge this server writes has ``created_cycle =
#: 0``, so its own edges are listed by descending ``edge_id``, a random identifier
#: that says nothing about when an edge was created.
_EDGE_ORDERING_NOTE = (
    "Edges are ordered by highest created_cycle first, and edges with the same "
    "created_cycle by descending edge_id. Edges written through this server all "
    "carry cycle 0, so they are listed by descending edge_id, which does not "
    "represent when they were created"
)


#: Default page size for the ``list_memory`` browse tool.  Matches the
#: store's own ``list_thoughts`` default so an unpaged listing behaves the
#: same whether driven through MCP or the core API directly.
DEFAULT_LIST_LIMIT = 50


#: Default number of edges returned by the ``list_edges`` browse tool.
#: Deliberately smaller than the store's own ``list_edges`` default (5000):
#: an MCP response is read into an agent's context, so a focused page is a
#: better default over the wire than a bulk dump.  Callers that genuinely want
#: more can raise ``limit`` explicitly.
DEFAULT_EDGE_LIST_LIMIT = 100


#: Largest page size any wire-supplied ``limit`` may request (``list_memory``,
#: ``list_edges``, ``query_memory``, and the recent-thoughts listing).  Mirrors
#: engrava's own ``list_edges`` ceiling.  A bound crossing the wire is a *scan
#: cap*: without an upper bound a caller can request the whole store in one
#: call, and without a lower bound a negative value reaches SQLite, which reads
#: ``LIMIT -1`` as "no limit" and defeats the cap entirely.
MAX_PAGE_LIMIT = 5000


#: Largest ``top_k`` the ranked search tools accept.  Lower than
#: :data:`MAX_PAGE_LIMIT` because a ranked window is read into an agent's
#: context rather than paged through.
MAX_TOP_K = 1000


class WireIntegerError(ValueError):
    """A JSON boolean or string where an integer argument was expected.

    A distinct type, so the refusal is recognised by what it is when it is
    reported, not by its text.  Pydantic reports it as a ``value_error`` whose
    context carries this exception.
    """


def _refuse_boolean_and_string(value: Any) -> Any:  # noqa: ANN401 -- a before-validator receives any JSON value
    """Refuse a JSON boolean or string where an integer is expected.

    Pydantic's lax integer accepts ``true`` as 1 and ``"3"`` as 3, against an
    advertised ``integer`` schema.  Its strict mode refuses those, but also
    refuses ``3.0``, which JSON Schema's ``integer`` admits as the integer it
    is.  So the two inputs that are not numbers are refused here, before the
    lax integer check, and every other value goes through that check unchanged:
    ``3.0`` is read as 3 and ``2.5`` is refused.

    Args:
        value: The raw JSON value supplied for an integer argument.

    Returns:
        ``value`` unchanged.

    Raises:
        WireIntegerError: If ``value`` is a boolean or a string.

    """
    if isinstance(value, bool | str):
        msg = "Input should be a valid integer, not a boolean or a string"
        raise WireIntegerError(msg)
    return value


#: Marks an integer supplied over the wire: a JSON number with no fractional
#: part.  A boolean or a numeric string is refused (``true`` is not 1, ``"3"``
#: is not 3); ``3.0`` stays accepted.  It goes last in an ``Annotated`` type,
#: after the ``Field`` bounds: a validator written before them hides the
#: ``int`` from the bounds, which then land in the advertised schema as the
#: unknown keywords ``ge`` and ``le``.  Placed last it adds nothing to the
#: schema, which stays that of a plain bounded ``int``.
_WIRE_INT = BeforeValidator(_refuse_boolean_and_string)


#: A boolean supplied over the wire: only JSON ``true`` and ``false``.  A
#: number such as ``1`` or a string such as ``"yes"`` is refused.
WireBool = Annotated[bool, Strict()]


#: A page size supplied over the wire: at least one row, never more than the
#: scan cap.  Expressed as an annotated type so the bound lands in the
#: *advertised* MCP tool schema and pydantic enforces it at the protocol layer.
PageLimit = Annotated[int, Field(ge=1, le=MAX_PAGE_LIMIT), _WIRE_INT]


#: A ranked-window size supplied over the wire.
TopK = Annotated[int, Field(ge=1, le=MAX_TOP_K), _WIRE_INT]


#: Largest value SQLite's ``INTEGER`` storage class can bind: a signed 64-bit
#: integer.  Binding anything outside ``[SQLITE_MIN_BOUND_INT,
#: SQLITE_MAX_BOUND_INT]`` does not reach SQLite at all — the ``sqlite3``
#: driver itself raises a bare ``OverflowError`` while converting the Python
#: ``int``, with no argument name or context attached.  Every wire-supplied
#: integer that ends up bound into a SQLite parameter must therefore be
#: constrained to this range before it can reach a bind call.
SQLITE_MAX_BOUND_INT = 2**63 - 1


#: Smallest value SQLite's ``INTEGER`` storage class can bind — the other end
#: of :data:`SQLITE_MAX_BOUND_INT`.
SQLITE_MIN_BOUND_INT = -(2**63)


#: A page offset supplied over the wire.  Zero is a valid page start.  The
#: upper bound is not "no ceiling" (an earlier version of this comment claimed
#: exactly that): ``offset`` is bound into a SQLite query parameter, so it is
#: constrained to SQLite's own signed-64-bit integer ceiling, the same as any
#: other SQLite-bound integer crossing this wire.
PageOffset = Annotated[int, Field(ge=0, le=SQLITE_MAX_BOUND_INT), _WIRE_INT]


#: Smallest and largest relative expiry, in seconds, ``store_thought`` accepts:
#: one second to 100 years of 365.25 days.  The floor keeps a caller from
#: creating a thought that is already expired; the ceiling is this surface's own
#: bound, stated in the schema, well inside the range of a ``datetime``.
MIN_EXPIRES_AFTER_SECONDS = 1
MAX_EXPIRES_AFTER_SECONDS = 3_155_760_000


#: A relative expiry supplied over the wire, in whole seconds.
ExpiresAfterSeconds = Annotated[
    int, Field(ge=MIN_EXPIRES_AFTER_SECONDS, le=MAX_EXPIRES_AFTER_SECONDS), _WIRE_INT
]


#: An ``updated_cycle`` filter bound (``min_cycle`` / ``max_cycle`` on
#: ``list_memory``) supplied over the wire.  Bound into a SQLite comparison,
#: so — like :data:`PageOffset` — it is constrained to SQLite's own bind
#: range.  Unlike ``offset`` the lower end is left at SQLite's own floor
#: rather than 0: a negative bound is harmless (``updated_cycle`` is always
#: non-negative, so it simply excludes nothing) and rejecting it would change
#: accepted-input behaviour beyond what avoiding the overflow requires.
CycleFilterBound = Annotated[
    int, Field(ge=SQLITE_MIN_BOUND_INT, le=SQLITE_MAX_BOUND_INT), _WIRE_INT
]


#: A metadata-filter key accepted on ``list_edges``.  The thin surface accepts
#: only simple, top-level field names — a dotted or bracketed key (``a.b``,
#: ``tags[0]``) would build a nested engrava JSONPath (``$.a.b``, ``$.tags[0]``)
#: and reach nested metadata the MCP surface deliberately does not support, so
#: it is rejected at the boundary before any path is constructed.
METADATA_FIELD_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


#: A field path in a thought's metadata, as a filter names it: one or more field
#: names joined by dots, for example ``source.kind``.
METADATA_PATH_PATTERN = re.compile(r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")


#: A field path in a thought's metadata, as an argument that names one takes it.
MetadataPath = Annotated[str, Field(pattern=METADATA_PATH_PATTERN.pattern)]


#: Most paths a ``collapse_key`` may list.  engrava reads one JSON path per
#: component for every candidate of a collapsed search, so the cap bounds that
#: work.  It is this server's own bound, with no counterpart in the library.
MAX_COLLAPSE_PATHS = 8


#: The unit key of a collapsed search: one to :data:`MAX_COLLAPSE_PATHS` metadata
#: paths, which together name the unit a thought belongs to.  Used as
#: ``CollapseKey | None``.
CollapseKey = Annotated[list[MetadataPath], Field(min_length=1, max_length=MAX_COLLAPSE_PATHS)]


#: How many rows of one unit a collapsed search keeps: at least one, never more
#: than a ranked window holds.
CollapseDepth = Annotated[int, Field(ge=1, le=MAX_TOP_K), _WIRE_INT]


#: Longest ``essence`` engrava stores, in characters.
MAX_ESSENCE_LENGTH = 200


#: A thought's ``essence``: 1 to 200 characters, as engrava's thought model
#: requires.  The bounds are published in the tool's input schema, so a client
#: learns them from ``tools/list`` instead of from a failed call.
Essence = Annotated[str, Field(min_length=1, max_length=MAX_ESSENCE_LENGTH)]


#: A thought's ``content``: at least one character, as engrava requires.
Content = Annotated[str, Field(min_length=1)]


#: A thought's ``source``: at least one character, as engrava requires.
Source = Annotated[str, Field(min_length=1)]


#: An action's ``intent``: at least one character, as engrava requires.
Intent = Annotated[str, Field(min_length=1)]


#: A ``confidence`` estimate: a JSON number from 0.0 to 1.0, as engrava
#: requires.  A boolean or a string is refused.  Optional on the tools that take
#: it, so it is used as ``Confidence | None``.
Confidence = Annotated[float, Field(ge=0.0, le=1.0), Strict()]


#: An edge ``weight``: a JSON number from 0.0 to 1.0, as engrava requires.  A
#: boolean or a string is refused.
EdgeWeight = Annotated[float, Field(ge=0.0, le=1.0), Strict()]


#: Every character class member that Python's :meth:`str.isspace` is true for,
#: written as ``\uXXXX`` escapes.  engrava refuses an identifier for which
#: ``v.strip()`` is empty, and ``strip`` removes exactly these characters.  The
#: shorthand ``\S`` is not that set: it leaves out U+001C to U+001F, which
#: Python treats as whitespace, and counts U+FEFF as whitespace, which Python
#: does not.  An explicit class reads the same in pydantic's regex engine and in
#: ECMA-262, the two engines a client or this server may apply the pattern with.
_WHITESPACE_CLASS = (
    r"\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a"
    r"\u2028\u2029\u202f\u205f\u3000"
)


#: A caller-supplied identifier engrava validates (a new thought's or edge's
#: own id, and an edge's endpoints): at least one character that is not
#: whitespace.  The pattern is unanchored, so it matches a string that has any
#: such character, in every dialect.  A lookup id is not constrained: engrava
#: does not refuse it, and the schema publishes nothing engrava does not
#: enforce.
SuppliedId = Annotated[str, Field(pattern=f"[^{_WHITESPACE_CLASS}]")]


def _state_key_rule(pattern: str, stray: str) -> Callable[[dict[str, Any]], None]:
    """Build the edit that moves a dictionary's key rule into ``propertyNames``.

    Pydantic turns a pattern on a dictionary's key type into
    ``patternProperties``, which a JSON Schema validator reads as "keys matching
    this must have this value type" and then lets any other key through.  The
    rule has to be ``propertyNames`` to constrain every key, and the value type
    moves to ``additionalProperties``, which applies to every key.

    The rule is the key pattern and a second clause with no anchor that refuses
    any character outside the class.  ``jsonschema`` applies ``pattern`` with
    Python's ``re.search``, whose ``$`` also matches before a final newline, so
    the first clause alone would accept a key that ends in a newline there; the
    second clause refuses it in every dialect.

    Args:
        pattern: The key pattern, anchored.
        stray: A character class that matches any character the pattern's keys
            may not contain.

    Returns:
        A function that edits the schema pydantic generated, in place.

    """

    def state(schema: dict[str, Any]) -> None:
        (value_schema,) = schema.pop("patternProperties").values()
        schema["additionalProperties"] = value_schema
        schema["propertyNames"] = {"pattern": pattern, "not": {"pattern": stray}}

    return state


#: The key rule of an edge's metadata and of a thought's metadata: simple field names.
_state_metadata_key_rule = _state_key_rule(METADATA_FIELD_NAME_PATTERN.pattern, "[^A-Za-z0-9_]")


#: The key rule of a metadata filter: a field path.
_state_metadata_path_rule = _state_key_rule(METADATA_PATH_PATTERN.pattern, "[^A-Za-z0-9_.]")


#: The ``metadata`` of an edge written through ``link_thoughts``: keys are simple
#: field names (:data:`METADATA_FIELD_NAME_PATTERN`) and values are JSON scalars,
#: which is what ``list_edges`` can filter on.  The server-side check uses the
#: pattern's string, which pydantic's default regex engine applies with ``$`` as
#: the end of the input, as ``fullmatch`` does.  A compiled pattern would select
#: Python's ``re``, where ``$`` also matches before a final newline.
EdgeMetadata = Annotated[
    dict[Annotated[str, Field(pattern=METADATA_FIELD_NAME_PATTERN.pattern)], JsonScalar],
    Field(json_schema_extra=_state_metadata_key_rule),
]


#: The fields ``update_thought`` can clear.  Among the fields that tool updates,
#: ``confidence`` and ``metadata`` are the ones engrava lets be emptied.
ClearableThoughtField = Literal["confidence", "metadata"]


#: The grammar of a memory scope name, repeated from engrava, which exports it only
#: from a module this server may not import.  A name is 1 to 64 characters of
#: lowercase letters, digits and ``_ . : -``, starting with a letter or digit.  A
#: test pins this string equal to engrava's.  Pydantic applies it with ``$`` as the
#: end of the input, so a name with a trailing newline is refused.
SCOPE_NAME_PATTERN = "^[a-z0-9][a-z0-9_.:-]{0,63}$"


#: What a scope name is, in the words of a refusal and of a description.
SCOPE_NAME_RULE = (
    "1 to 64 characters of lowercase letters, digits and the characters _ . : -, "
    "starting with a letter or a digit"
)


#: The metadata key that carries a thought's scope.  It is set by the ``scope``
#: argument and kept by ``update_thought``, so a caller's ``metadata`` may not name it.
SCOPE_METADATA_KEY = "scope"


#: What a resource URI or a prompt argument writes for the default scope.  A URI has
#: no JSON ``null``, and no scope name can be this, because a name starts with a
#: letter or a digit.
DEFAULT_SCOPE_LITERAL = "_default"


#: A memory scope name supplied over the wire.  The default scope is ``None`` where
#: a tool takes ``ScopeName | None``.  Scope is a label for organising memory, not
#: access control.
ScopeName = Annotated[str, Field(pattern=SCOPE_NAME_PATTERN)]


#: The scopes a read selects: at least one item, each a scope name or ``null`` for
#: the default scope.  Used as ``Scopes | None``; omitted or ``null`` means every scope.
Scopes = Annotated[list[ScopeName | None], Field(min_length=1)]


#: A thought's ``metadata`` on ``store_thought`` and ``update_thought``: keys are
#: simple field names, and a value is a JSON scalar or an object of the same shape.
#: Arrays are refused.  The schema states the top level; the tool body checks the
#: nested levels, because a recursive schema is not read by every client.
ThoughtMetadata = Annotated[
    dict[
        Annotated[str, Field(pattern=METADATA_FIELD_NAME_PATTERN.pattern)],
        JsonScalar | dict[str, object],
    ],
    Field(json_schema_extra=_state_metadata_key_rule),
]


#: A ``metadata_equals`` filter on a thought: field path to the required scalar.
MetadataPathEquals = Annotated[
    dict[Annotated[str, Field(pattern=METADATA_PATH_PATTERN.pattern)], JsonScalar],
    Field(json_schema_extra=_state_metadata_path_rule),
]


#: A ``metadata_in`` filter on a thought: field path to the list of allowed scalars.
MetadataPathIn = Annotated[
    dict[Annotated[str, Field(pattern=METADATA_PATH_PATTERN.pattern)], list[JsonScalar]],
    Field(json_schema_extra=_state_metadata_path_rule),
]


class EmptyProvenanceFilterError(ValueError):
    """A ``provenance_filter`` that names no identity to match.

    A distinct type, so the refusal is recognised by what it is when it is
    reported, not by its text.  Pydantic reports it as a ``value_error`` whose
    context carries this exception.
    """


class ProvenanceFilter(BaseModel):
    """The ``provenance_filter`` of ``list_memory``: the identity a thought's provenance records.

    Provenance is an unverified hint the writer recorded, not an identity this
    server checks.  The two keys are the scalar identity fields of engrava's
    provenance record.  Each is text when given; a ``null`` is refused, and at
    least one key must be given.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"minProperties": 1})

    # Absent is allowed and null is not, so the default is not a str: the keys the
    # caller gave are ``model_fields_set``, and the compiler reads only those.
    session_id: str = Field(default=None)  # type: ignore[assignment]  # absent, never null
    actor_id: str = Field(default=None)  # type: ignore[assignment]  # absent, never null

    @model_validator(mode="after")
    def _name_an_identity(self) -> ProvenanceFilter:
        """Refuse a filter that has no key to match.

        Returns:
            The filter itself.

        Raises:
            EmptyProvenanceFilterError: If no key was given.

        """
        if not self.model_fields_set:
            msg = "provenance_filter must name session_id, actor_id or both"
            raise EmptyProvenanceFilterError(msg)
        return self


#: Default number of thoughts the ``summarize_recent_memory`` prompt asks
#: the assistant to consider when the caller omits ``limit``.  Kept small
#: so the summary stays focused rather than embedding the whole store.
DEFAULT_SUMMARY_LIMIT = 5


#: MIME type advertised for every ``engrava://`` resource.  Resource
#: handlers return a JSON document as text, so clients receive a stable,
#: machine-parseable content type.
RESOURCE_MIME_TYPE = "application/json"


#: Default edge weight when a caller does not supply one.
DEFAULT_EDGE_WEIGHT = 1.0


#: Cycle counter assigned to thoughts and edges created through the MCP
#: write surface.  This API consumer has no notion of a cognitive cycle
#: clock, so new records start at the origin cycle.
INITIAL_CYCLE = 0


#: A valid MindQL ``FIND`` query, embedded verbatim in the actionable hints
#: that ``query_memory`` returns when a caller sends a malformed or
#: unsupported query.  Showing one correct example is the fastest way to get
#: a client back onto the supported path; it deliberately demonstrates only
#: the ``FIND`` command, never raw SQL.
FIND_QUERY_EXAMPLE = "FIND thoughts WHERE lifecycle_status = 'ACTIVE' LIMIT 10"
