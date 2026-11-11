"""Shared constants, numeric bounds, and simple wire-level type aliases for the server."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import Field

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


#: The ordering clause shared by every description of cycle-ordered output
#: (the ``list_memory`` tool, the ``engrava://recent`` resource, and the
#: ``summarize_recent_memory`` prompt).  Cognitive cycles are a signal the
#: consuming application supplies (see engrava's
#: :meth:`~engrava.SqliteEngravaCore.list_thoughts`); an MCP client has none,
#: so every thought this server writes stamps ``created_cycle =
#: updated_cycle = 0`` and no update advances it.  Ordering by descending
#: ``updated_cycle`` is real, but the underlying query has no tiebreaker, so
#: SQLite guarantees nothing at all about how the tied rows come back
#: relative to each other — a fixed rule is exactly the kind of guarantee
#: this constant must not assert, no matter how it is phrased.  Say only
#: what is true: the order among ties is unspecified and carries no
#: recency meaning.  Stated once so the tool description and the resource
#: description cannot drift apart.
_CYCLE_ORDERING_NOTE = (
    "ordered by highest cognitive cycle first; thoughts written through "
    "this server all carry cycle 0, so their relative order is "
    "unspecified and does not represent recency"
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


#: A page size supplied over the wire: at least one row, never more than the
#: scan cap.  Expressed as an annotated type so the bound lands in the
#: *advertised* MCP tool schema and pydantic enforces it at the protocol layer.
PageLimit = Annotated[int, Field(ge=1, le=MAX_PAGE_LIMIT)]


#: A ranked-window size supplied over the wire.
TopK = Annotated[int, Field(ge=1, le=MAX_TOP_K)]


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
PageOffset = Annotated[int, Field(ge=0, le=SQLITE_MAX_BOUND_INT)]


#: An ``updated_cycle`` filter bound (``min_cycle`` / ``max_cycle`` on
#: ``list_memory``) supplied over the wire.  Bound into a SQLite comparison,
#: so — like :data:`PageOffset` — it is constrained to SQLite's own bind
#: range.  Unlike ``offset`` the lower end is left at SQLite's own floor
#: rather than 0: a negative bound is harmless (``updated_cycle`` is always
#: non-negative, so it simply excludes nothing) and rejecting it would change
#: accepted-input behaviour beyond what avoiding the overflow requires.
CycleFilterBound = Annotated[int, Field(ge=SQLITE_MIN_BOUND_INT, le=SQLITE_MAX_BOUND_INT)]


#: A metadata-filter key accepted on ``list_edges``.  The thin surface accepts
#: only simple, top-level field names — a dotted or bracketed key (``a.b``,
#: ``tags[0]``) would build a nested engrava JSONPath (``$.a.b``, ``$.tags[0]``)
#: and reach nested metadata the MCP surface deliberately does not support, so
#: it is rejected at the boundary before any path is constructed.
METADATA_FIELD_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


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
