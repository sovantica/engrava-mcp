"""Registers the MCP tools on a server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

from engrava import (
    ActionStatus,
    ActionType,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
    VerificationStatus,
)
from mcp.types import ToolAnnotations
from pydantic import Field

from engrava_mcp.constants import (
    _CYCLE_ORDERING_NOTE,
    _EDGE_ORDERING_NOTE,
    DEFAULT_EDGE_LIST_LIMIT,
    DEFAULT_EDGE_WEIGHT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_TOP_K,
    MAX_PAGE_LIMIT,
    ClearableThoughtField,
    CollapseDepth,
    CollapseKey,
    Confidence,
    Content,
    CycleFilterBound,
    EdgeDirection,
    EdgeMetadata,
    EdgeWeight,
    Essence,
    ExpiresAfterSeconds,
    Intent,
    JsonScalar,
    MetadataPathEquals,
    MetadataPathIn,
    PageLimit,
    PageOffset,
    ProvenanceFilter,
    ScopeName,
    Scopes,
    Source,
    SuppliedId,
    ThoughtMetadata,
    TopK,
    WireBool,
)
from engrava_mcp.errors import _tool_errors
from engrava_mcp.provider import StoreProvider
from engrava_mcp.tools.actions import get_actions_impl, store_action_impl, update_action_impl
from engrava_mcp.tools.edges import (
    delete_edge_impl,
    get_edges_impl,
    invalidate_edge_impl,
    link_thoughts_impl,
    list_edges_impl,
)
from engrava_mcp.tools.journal import verify_journal_impl
from engrava_mcp.tools.query import query_memory_impl
from engrava_mcp.tools.search import search_keywords_impl, search_memory_impl
from engrava_mcp.tools.thoughts import (
    delete_thought_impl,
    get_thought_impl,
    invalidate_thought_impl,
    list_memory_impl,
    memory_stats_impl,
    store_thought_impl,
    update_thought_impl,
)

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

_READ_ONLY = ToolAnnotations(read_only_hint=True)


#: The description of an optional argument of an update tool (``update_thought``,
#: ``update_action``): leaving it out and sending ``null`` mean the same.
_UNCHANGED = "Omit, or send null, to leave unchanged."


#: The one sentence every description that mentions scope carries.
_SCOPE_IS_A_LABEL = (
    "A scope is a label for organising memory, not access control: nothing stops a "
    "call from reading another scope."
)


#: What a thought read's ``scopes`` argument means, for the argument's description.
_SCOPES_ARGUMENT = (
    "Read only thoughts in these scopes: a list of scope names, where null names the "
    "default scope (thoughts stored without a scope). Omit, or send null, to read every "
    "scope. " + _SCOPE_IS_A_LABEL
)


#: What ``metadata_equals`` means on a thought read.
_METADATA_EQUALS_ARGUMENT = (
    "Keep only thoughts whose metadata holds each of these values: a mapping of field "
    "path to the value it must equal. A path names a field or a dotted path into nested "
    "metadata, for example source.kind. The path scope is not accepted: use scopes."
)


#: What ``metadata_in`` means on a thought read.
_METADATA_IN_ARGUMENT = (
    "Keep only thoughts whose metadata holds, for each path, one of the listed values: a "
    "mapping of field path to the allowed values. An empty list matches nothing. The path "
    "scope is not accepted: use scopes."
)


#: What ``visibility`` means on a thought read.
_VISIBILITY_FILTER_ARGUMENT = (
    "Keep only thoughts whose own visibility field has this value. It filters the "
    "thought's visibility field and is not access control."
)


#: What ``collapse_key`` means on ``search_memory``.
_COLLAPSE_KEY_ARGUMENT = (
    "Keep only the best-ranked rows of each unit: one to 8 metadata paths, such as "
    "source.session, that together name a thought's unit. A path names a field or a dotted "
    "path into nested metadata. The path scope is not accepted: use scopes to choose "
    "scopes. Omit, or send null, for no collapse."
)


#: What ``collapse_max_per_unit`` means on ``search_memory``.
_COLLAPSE_DEPTH_ARGUMENT = (
    "How many rows of each unit to keep, 1 to 1000. Omit, or send null, to keep one. It "
    "needs collapse_key and is refused without it."
)


#: Annotation for a non-idempotent, non-destructive write.  Covers creating
#: a new thought node (repeating the call creates another node), creating a
#: typed edge (an edge is unique per source/target/type, so repeating an
#: identical link is rejected rather than converging), and updating a
#: thought (every call refreshes ``updated_at`` and, on a journal-enabled
#: store, appends a journal entry, so a retried identical call has
#: observable effects even though the visible fields converge on the same
#: values) — none of these is safe for a client to blindly retry.
_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False)


#: Annotation for a non-destructive write that is idempotent: advancing an action
#: (``update_action``).  It is idempotent because engrava answers an identical
#: repeat, a call that gives each field the value the action already holds, before it
#: writes, journals or recomputes anything: the record comes back unchanged, so a
#: repeat leaves the same end state and no further observable effect, on every
#: deployment.  It is not destructive: it moves a status along the action's state
#: machine and sets a verification status, and removes nothing.
_WRITE_IDEMPOTENT = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True
)


#: Annotation for a destructive but idempotent write (deleting a thought or
#: edge, ``invalidate_edge``).  It is marked idempotent because deleting an
#: already-absent identifier is a no-op that returns ``deleted=False`` and
#: leaves the same end state (the record is gone either way), and because
#: invalidating an edge again with the same instant changes no column, bumps no
#: revision and appends no journal entry.  A client may safely retry either.
_WRITE_DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True
)


#: Annotation for a destructive write that is not idempotent: closing a thought's
#: validity window (``invalidate_thought``).  It is destructive because it
#: overwrites a bound this server cannot restore: an earlier ``valid_until`` can
#: be set back by calling again with it, but a window that was open (no
#: ``valid_until``) cannot be reopened through this server.  It is not idempotent
#: because a repeat is observable even though the stored bound converges: it
#: refreshes the thought's ``updated_at`` and revision on every call.  A client
#: should not retry it blindly.
_WRITE_DESTRUCTIVE_REPEATED = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False
)


# Two sets of texts are kept because a user can turn the unprompted use of the memory off
# (``ENGRAVA_MCP_PROACTIVE``).  The first set, with the instructions that go with it, asks an
# assistant to use the memory by itself.  The second is what release 0.8.1 served, word for word,
# and does not ask.  A set is served whole: how an assistant behaves with a mixture of the two is
# not known.
class _ToolTexts(NamedTuple):
    """The descriptions of the tools whose text depends on ``ENGRAVA_MCP_PROACTIVE``."""

    search_memory: str
    store_thought: str
    update_thought: str
    invalidate_thought: str


#: What the tools say when the server asks the assistant to use the memory by itself.
_PROACTIVE_TEXTS = _ToolTexts(
    search_memory=(
        "Hybrid ranked search (lexical + vector + recency) over stored "
        "memory. Keyword matching has no stemming: invoice does not match "
        "invoices. If nothing relevant turns up, search again with a keyword "
        "prefix: invoice* matches invoices and invoiced. "
        "Returns ranked thought identifiers with scores, each hit's "
        "essence (null when the thought was deleted after ranking or its "
        "record could not be read) and the search backends that were "
        "available. Optionally narrow it by thought type, lifecycle status, "
        "priority, visibility, scopes, or metadata (metadata_equals and "
        "metadata_in, which map a field path such as source.kind to a value "
        "or a list of values). Every filter is applied before ranking, so "
        "top_k returns up to that many matching thoughts, and without "
        "collapse a short list means fewer matching thoughts ranked; a "
        "filtered response carries a "
        "filtered block that repeats the filters you sent. One limit: "
        "keyword (BM25) scores are computed over the whole store, so a "
        "thought a filter excludes can still change an included thought's "
        "keyword score, and with it which included thoughts are returned and "
        "in what order; it never appears in the results. "
        f"{_SCOPE_IS_A_LABEL} "
        "Set collapse_key to keep only the best-ranked rows of each unit, a "
        "unit being the thoughts that hold the same value at every path of "
        "the key, and collapse_max_per_unit to keep more than one row per "
        "unit (it needs collapse_key). Collapse runs after every filter, so "
        "a unit's representative is chosen among matching thoughts only, and "
        "a response with collapse_key carries a collapse block with the key "
        "you sent and the depth that ran. A thought missing any path of the "
        "key is its own unit and is never collapsed with another. A thought "
        "with null at any path of the key is its own unit too. Values are "
        'compared as SQLite reads them: true and 1 are one unit, "1" is '
        "another, and an object is compared by the compact JSON text SQLite "
        "returns when it extracts it (insignificant whitespace removed, "
        "member order kept), so the same keys in another order are two "
        "units, and an object is one unit with a string equal to that "
        "compact text but not with a string holding the text with spaces. "
        "Collapse is not a filter: it never changes which thoughts are "
        "eligible, but setting it widens the candidate pool, which can "
        "rescale the keyword scores and change the order among units, so a "
        "collapsed result is not always a subset of the uncollapsed one in "
        "the same order. Collapse fills freed slots only from that bounded "
        "pool, so a collapsed search can return fewer than top_k results "
        "while more matching thoughts or distinct units exist. Archived "
        "thoughts are excluded from ranking by "
        "default; set include_archived=true to admit them alongside the "
        "others, or set lifecycle_status=ARCHIVED to search them instead. "
        "For an exhaustive, unranked, paginated listing by "
        "those same fields, use list_memory instead. Recency takes part in "
        "the ranking only when you pass recency_now: an ISO-8601 timestamp "
        "giving the moment to measure age against (transaction time). "
        "With recency_now, search also judges expiry at that instant: a "
        "thought whose expiry falls after it is not excluded by expiry "
        "(the other filters, such as archived exclusion and the window, "
        "still apply), and one whose expiry falls before it is hidden. "
        "Without recency_now, expiry is judged on the server's clock."
    ),
    store_thought=(
        "Save a preference, decision, fact or other note to the memory store. "
        "For a preference or a decision leave thought_type out. "
        "Do not store passwords, API keys, tokens or other credentials: the "
        "store is an unencrypted file. Store where they are kept instead. "
        "Create a new thought node. Provide its essence (short canonical "
        "text) and full content; optionally set the thought type, "
        "priority, source, confidence, an expiry, metadata, a visibility "
        "and a scope. metadata is a mapping of field names to JSON scalars "
        "or objects of the same shape, with no lists, and it cannot hold the "
        "key scope; visibility is private, selective or public, and "
        "selective when omitted; scope sets the memory scope, the default "
        "scope when omitted. "
        f"{_SCOPE_IS_A_LABEL} Returns the created "
        "thought's identifier, key fields, expires_at (null when the "
        "thought has no expiry), scope (null for the default scope) and "
        "visibility. Without expires_after_seconds the thought "
        "gets the store's configured default expiry, if it has one. With "
        "deduplicate, an existing thought "
        "with the same content in the same scope may be returned unchanged, its expiry "
        "included, and expires_after_seconds is then ignored; its metadata "
        "and visibility are returned as they are, and the metadata and "
        "visibility you send are ignored too. The same content in two "
        "scopes is two thoughts. An expired "
        "thought is hidden from search_memory, which judges expiry at "
        "its recency_now when one is given and otherwise on the server's "
        "clock, and, by default, from list_memory, which judges it on the "
        "server's clock (include_expired shows it). It is still returned by "
        "get_thought and by query_memory FIND. It stays stored until "
        "delete_thought removes it, or until the cleanup pass of the "
        "memory engine acts on it. That pass runs when the host that "
        "operates the server calls it, or automatically on writes when "
        "the store's configuration sets ttl.check_every_n_operations. It "
        "follows the store's ttl.strategy: delete removes the thought; "
        "archive, the default, keeps it with lifecycle_status ARCHIVED "
        "and its expiry cleared, so it no longer counts as expired. No "
        "tool of this server runs the cleanup pass."
    ),
    update_thought=(
        "Update fields of an existing thought by identifier. The supplied "
        "fields replace the stored ones, and no earlier version stays "
        "searchable. Use it to fix a mistake in a note, in essence and "
        "content alike. When the fact itself changed, store a new thought "
        "that says what it replaces. Only the "
        "fields you supply change; omit the rest, or send null, to leave "
        "a field as it is. Can change essence, content, priority, "
        "lifecycle status, confidence, visibility and metadata. metadata "
        "replaces the stored metadata whole and cannot hold the key scope. "
        "This tool takes no scope argument and keeps the scope the thought "
        "has, so a metadata change or a clear of metadata leaves the scope "
        "in place. To remove the confidence or the metadata, name it in "
        "clear."
    ),
    invalidate_thought=(
        "Closes the thought's validity window at valid_until, an ISO-8601 "
        "timestamp that you must give (a value without an offset is read as "
        "UTC). Not a delete: the thought stays stored and readable. "
        "search_memory can still return the thought, and the hit does not "
        "show that it is closed. No other "
        "record's validity is changed (no cascade). A store configured to run "
        "its expiry cleanup on writes may run it during this call. "
        "An earlier valid_until is overwritten. "
        "Calling this again with the earlier value sets it back, but a window "
        "that was open (no valid_until) cannot be reopened through this "
        "server. Returns the thought's identifier, valid_from and valid_until."
    ),
)


#: What the tools say when it does not ask: the texts of release 0.8.1.
_ON_REQUEST_TEXTS = _ToolTexts(
    search_memory=(
        "Hybrid ranked search (lexical + vector + recency) over stored "
        "memory. Returns ranked thought identifiers with scores, each hit's "
        "essence (null when the thought was deleted after ranking or its "
        "record could not be read) and the search backends that were "
        "available. Optionally narrow it by thought type, lifecycle status, "
        "priority, visibility, scopes, or metadata (metadata_equals and "
        "metadata_in, which map a field path such as source.kind to a value "
        "or a list of values). Every filter is applied before ranking, so "
        "top_k returns up to that many matching thoughts, and without "
        "collapse a short list means fewer matching thoughts ranked; a "
        "filtered response carries a "
        "filtered block that repeats the filters you sent. One limit: "
        "keyword (BM25) scores are computed over the whole store, so a "
        "thought a filter excludes can still change an included thought's "
        "keyword score, and with it which included thoughts are returned and "
        "in what order; it never appears in the results. "
        f"{_SCOPE_IS_A_LABEL} "
        "Set collapse_key to keep only the best-ranked rows of each unit, a "
        "unit being the thoughts that hold the same value at every path of "
        "the key, and collapse_max_per_unit to keep more than one row per "
        "unit (it needs collapse_key). Collapse runs after every filter, so "
        "a unit's representative is chosen among matching thoughts only, and "
        "a response with collapse_key carries a collapse block with the key "
        "you sent and the depth that ran. A thought missing any path of the "
        "key is its own unit and is never collapsed with another. Values are "
        'compared as SQLite reads them: true and 1 are one unit, "1" is '
        "another, and an object is compared by the compact JSON text SQLite "
        "returns when it extracts it (insignificant whitespace removed, "
        "member order kept), so the same keys in another order are two "
        "units, and an object is one unit with a string equal to that "
        "compact text but not with a string holding the text with spaces. "
        "Collapse is not a filter: it never changes which thoughts are "
        "eligible, but setting it widens the candidate pool, which can "
        "rescale the keyword scores and change the order among units, so a "
        "collapsed result is not always a subset of the uncollapsed one in "
        "the same order. Collapse fills freed slots only from that bounded "
        "pool, so a collapsed search can return fewer than top_k results "
        "while more matching thoughts or distinct units exist. Archived "
        "thoughts are excluded from ranking by "
        "default; set include_archived=true to admit them alongside the "
        "others, or set lifecycle_status=ARCHIVED to search them instead. "
        "For an exhaustive, unranked, paginated listing by "
        "those same fields, use list_memory instead. Recency takes part in "
        "the ranking only when you pass recency_now: an ISO-8601 timestamp "
        "giving the moment to measure age against (transaction time). "
        "With recency_now, search also judges expiry at that instant: a "
        "thought whose expiry falls after it is not excluded by expiry "
        "(the other filters, such as archived exclusion and the window, "
        "still apply), and one whose expiry falls before it is hidden. "
        "Without recency_now, expiry is judged on the server's clock."
    ),
    store_thought=(
        "Create a new thought node. Provide its essence (short canonical "
        "text) and full content; optionally set the thought type, "
        "priority, source, confidence, an expiry, metadata, a visibility "
        "and a scope. metadata is a mapping of field names to JSON scalars "
        "or objects of the same shape, with no lists, and it cannot hold the "
        "key scope; visibility is private, selective or public, and "
        "selective when omitted; scope sets the memory scope, the default "
        "scope when omitted. "
        f"{_SCOPE_IS_A_LABEL} Returns the created "
        "thought's identifier, key fields, expires_at (null when the "
        "thought has no expiry), scope (null for the default scope) and "
        "visibility. Without expires_after_seconds the thought "
        "gets the store's configured default expiry, if it has one. With "
        "deduplicate, an existing thought "
        "with the same content in the same scope may be returned unchanged, its expiry "
        "included, and expires_after_seconds is then ignored; its metadata "
        "and visibility are returned as they are, and the metadata and "
        "visibility you send are ignored too. The same content in two "
        "scopes is two thoughts. An expired "
        "thought is hidden from search_memory, which judges expiry at "
        "its recency_now when one is given and otherwise on the server's "
        "clock, and, by default, from list_memory, which judges it on the "
        "server's clock (include_expired shows it). It is still returned by "
        "get_thought and by query_memory FIND. It stays stored until "
        "delete_thought removes it, or until the cleanup pass of the "
        "memory engine acts on it. That pass runs when the host that "
        "operates the server calls it, or automatically on writes when "
        "the store's configuration sets ttl.check_every_n_operations. It "
        "follows the store's ttl.strategy: delete removes the thought; "
        "archive, the default, keeps it with lifecycle_status ARCHIVED "
        "and its expiry cleared, so it no longer counts as expired. No "
        "tool of this server runs the cleanup pass."
    ),
    update_thought=(
        "Update fields of an existing thought by identifier. Only the "
        "fields you supply change; omit the rest, or send null, to leave "
        "a field as it is. Can change essence, content, priority, "
        "lifecycle status, confidence, visibility and metadata. metadata "
        "replaces the stored metadata whole and cannot hold the key scope. "
        "This tool takes no scope argument and keeps the scope the thought "
        "has, so a metadata change or a clear of metadata leaves the scope "
        "in place. To remove the confidence or the metadata, name it in "
        "clear."
    ),
    invalidate_thought=(
        "Closes the thought's validity window at valid_until, an ISO-8601 "
        "timestamp that you must give (a value without an offset is read as "
        "UTC). Not a delete: the thought stays stored and readable. No other "
        "record's validity is changed (no cascade). A store configured to run "
        "its expiry cleanup on writes may run it during this call. "
        "An earlier valid_until is overwritten. "
        "Calling this again with the earlier value sets it back, but a window "
        "that was open (no valid_until) cannot be reopened through this "
        "server. Returns the thought's identifier, valid_from and valid_until."
    ),
)


# C901: the mccabe count is inflated by the nested ``@server.tool`` handler
# definitions (one trivial delegating wrapper per tool), not by branching logic
# — this function has a single branch, the read-only guard. Splitting the flat
# registration list would hurt readability, so the complexity cap is waived here
# deliberately.
def register_tools(  # noqa: C901
    server: MCPServer, provider: StoreProvider, *, read_only: bool, proactive: bool = True
) -> None:
    """Register the MCP tools on a server.

    The nine read tools (``get_thought``, ``search_memory``,
    ``search_keywords``, ``list_memory``, ``query_memory``,
    ``memory_stats``, ``get_edges``, ``list_edges``, ``get_actions``) are always
    registered.  The nine write tools, and ``verify_journal``, are registered
    only when ``read_only`` is ``False``; in read-only mode they are never
    advertised to clients.  ``verify_journal`` only reads, but it needs the
    full store: the read-only view has no journal check.

    Args:
        server: The server to register tools on.
        provider: Supplies the active store to each tool at call time.
        read_only: Whether this deployment is read-only. Callers should pass
            the same value used to decide the store ``provider`` was given
            (see :func:`build_server`), rather than re-reading
            :func:`_read_only_enabled` independently — reading it twice
            lets registration and store-wrapping disagree if the
            environment changes in between.
        proactive: Whether the server asks the assistant to use the memory by
            itself.  It selects the text of ``search_memory``, ``store_thought``,
            ``update_thought`` and ``invalidate_thought`` and changes nothing else.
            Callers should pass the value the server's instructions were chosen with.

    """
    texts = _PROACTIVE_TEXTS if proactive else _ON_REQUEST_TEXTS

    @server.tool(
        name="get_thought",
        description="Fetch a single thought by its identifier.",
        annotations=_READ_ONLY,
    )
    async def get_thought(thought_id: str) -> dict[str, Any]:
        async with _tool_errors():
            return await get_thought_impl(provider.require_read(), thought_id)

    @server.tool(
        name="search_memory",
        description=texts.search_memory,
        annotations=_READ_ONLY,
    )
    async def search_memory(
        query_text: str,
        top_k: TopK = DEFAULT_TOP_K,
        *,
        include_reflections: WireBool = True,
        thought_type: ThoughtType | None = None,
        lifecycle_status: LifecycleStatus | None = None,
        priority: Priority | None = None,
        recency_now: str | None = None,
        include_archived: WireBool = False,
        scopes: Annotated[Scopes | None, Field(description=_SCOPES_ARGUMENT)] = None,
        metadata_equals: Annotated[
            MetadataPathEquals | None, Field(description=_METADATA_EQUALS_ARGUMENT)
        ] = None,
        metadata_in: Annotated[
            MetadataPathIn | None, Field(description=_METADATA_IN_ARGUMENT)
        ] = None,
        visibility: Annotated[
            ThoughtVisibility | None, Field(description=_VISIBILITY_FILTER_ARGUMENT)
        ] = None,
        collapse_key: Annotated[
            CollapseKey | None, Field(description=_COLLAPSE_KEY_ARGUMENT)
        ] = None,
        collapse_max_per_unit: Annotated[
            CollapseDepth | None, Field(description=_COLLAPSE_DEPTH_ARGUMENT)
        ] = None,
    ) -> dict[str, Any]:
        async with _tool_errors():
            return await search_memory_impl(
                provider.require_read(),
                query_text,
                top_k=top_k,
                include_reflections=include_reflections,
                thought_type=thought_type,
                lifecycle_status=lifecycle_status,
                priority=priority,
                recency_now=recency_now,
                include_archived=include_archived,
                scopes=scopes,
                metadata_equals=metadata_equals,
                metadata_in=metadata_in,
                visibility=visibility,
                collapse_key=collapse_key,
                collapse_max_per_unit=collapse_max_per_unit,
            )

    @server.tool(
        name="list_memory",
        description=(
            "List stored thoughts with optional filters and "
            "pagination. Unlike search_memory this does no relevance ranking "
            f"and returns no scores: it is a plain browse over memory, "
            f"{_CYCLE_ORDERING_NOTE}. Filter by thought type, lifecycle status, "
            "priority, an updated-cycle range, visibility, scopes, metadata "
            "(metadata_equals and metadata_in, which map a field path such as "
            "source.kind to a value or a list of values), and provenance_filter "
            "(the session_id or actor_id a thought's writer recorded). Every "
            "filter is applied before the order, the limit and the offset, so "
            "a page is full whenever enough matching thoughts remain, and "
            "consecutive pages select each matching stored row once while the "
            "matching rows and their order do not change between them. "
            "Provenance is an unverified hint recorded by whoever wrote the thought, not an "
            "identity this server checks, and no tool of this server writes it, "
            "so on a store written only through this server provenance_filter "
            f"matches nothing. {_SCOPE_IS_A_LABEL} Page through results with "
            "limit and offset. Use this to enumerate memory by structured "
            "fields; use search_memory when you want the best matches for a "
            "query."
        ),
        annotations=_READ_ONLY,
    )
    async def list_memory(
        thought_type: ThoughtType | None = None,
        lifecycle_status: LifecycleStatus | None = None,
        priority: Priority | None = None,
        *,
        min_cycle: CycleFilterBound | None = None,
        max_cycle: CycleFilterBound | None = None,
        include_expired: WireBool = False,
        limit: PageLimit = DEFAULT_LIST_LIMIT,
        offset: PageOffset = 0,
        scopes: Annotated[Scopes | None, Field(description=_SCOPES_ARGUMENT)] = None,
        metadata_equals: Annotated[
            MetadataPathEquals | None, Field(description=_METADATA_EQUALS_ARGUMENT)
        ] = None,
        metadata_in: Annotated[
            MetadataPathIn | None, Field(description=_METADATA_IN_ARGUMENT)
        ] = None,
        visibility: Annotated[
            ThoughtVisibility | None, Field(description=_VISIBILITY_FILTER_ARGUMENT)
        ] = None,
        provenance_filter: Annotated[
            ProvenanceFilter | None,
            Field(
                description=(
                    "Keep only thoughts whose recorded provenance has these values: "
                    "session_id, actor_id or both, each equal to the given text. "
                    "Provenance is an unverified hint the writer recorded, not an identity."
                )
            ),
        ] = None,
    ) -> dict[str, Any]:
        async with _tool_errors():
            return await list_memory_impl(
                provider.require_read(),
                thought_type=thought_type,
                lifecycle_status=lifecycle_status,
                priority=priority,
                min_cycle=min_cycle,
                max_cycle=max_cycle,
                include_expired=include_expired,
                limit=limit,
                offset=offset,
                scopes=scopes,
                metadata_equals=metadata_equals,
                metadata_in=metadata_in,
                visibility=visibility,
                provenance_filter=provenance_filter,
            )

    @server.tool(
        name="search_keywords",
        description=(
            "Full-text BM25 keyword search over stored memory. Returns ranked "
            "thought identifiers with scores. It searches every scope and takes "
            "no filter; use search_memory with scopes for a scoped search. "
            "Archived thoughts are never returned; this tool has no filter to "
            "widen that."
        ),
        annotations=_READ_ONLY,
    )
    async def search_keywords(query: str, top_k: TopK = DEFAULT_TOP_K) -> dict[str, Any]:
        async with _tool_errors():
            return await search_keywords_impl(provider.require_read(), query, top_k=top_k)

    @server.tool(
        name="query_memory",
        description=(
            "Run a structured MindQL FIND query over stored memory, e.g. "
            "\"FIND thoughts WHERE lifecycle_status = 'ACTIVE' LIMIT 10\". "
            "Only the FIND command is supported, and only against thoughts, "
            "edges, or actions — FIND embeddings is refused, since a stored "
            "embedding is raw vector bytes with no JSON representation. "
            "FIND thoughts and FIND edges also take the temporal predicates "
            "valid_at '<ISO-8601 timestamp>' and valid_now, which keep the rows "
            "whose validity window covers that moment; FIND actions refuses them. "
            "Results are capped at "
            f"{MAX_PAGE_LIMIT} rows: a query with no LIMIT clause gets this "
            "cap injected, and a LIMIT above it is refused rather than "
            "truncated. The limit argument, if given, always replaces any "
            "LIMIT already in the query text, and the offset argument, if "
            "given, always replaces any OFFSET already in the query text; "
            "neither is ever combined with the query's own. The response "
            "carries the limit and offset actually executed. Every FIND has "
            "a total order, with or without an ORDER BY, so consecutive pages "
            "return each matching row once while the matching rows and their "
            "sort values do not change between calls; valid_now is resolved on "
            "each call, so page with a fixed valid_at instead when a validity "
            "window might close between pages. FIND has no scope or metadata "
            "predicate, so it reads every scope; for a scoped read use "
            "list_memory (thoughts) or list_edges (edges)."
        ),
        annotations=_READ_ONLY,
    )
    async def query_memory(
        query: str,
        limit: PageLimit | None = None,
        offset: PageOffset | None = None,
    ) -> dict[str, Any]:
        async with _tool_errors():
            return await query_memory_impl(
                provider.require_read(), query, limit=limit, offset=offset
            )

    @server.tool(
        name="memory_stats",
        description=(
            "Return aggregate statistics about the memory store: thought and "
            "edge counts, total storage size, and embedding coverage (how many "
            "thoughts that should have their own embedding have one, how many "
            "have none, and the recorded embedding model and dimension; null "
            "when the store has no embedding provider and no stored "
            "embeddings, or when metrics collection is disabled). If the "
            "store's metrics "
            "collection is disabled, the counts in this response are "
            "zero-filled placeholders rather than a real measurement — check "
            "the 'measured' flag to tell the two cases apart."
        ),
        annotations=_READ_ONLY,
    )
    async def memory_stats() -> dict[str, Any]:
        async with _tool_errors():
            return await memory_stats_impl(provider.require_read())

    @server.tool(
        name="get_edges",
        description=(
            "Fetch the edges connected to a thought by its identifier. Choose "
            "the direction: OUT for edges leaving the thought, IN for edges "
            "arriving at it, or BOTH (the default) for either. Returns full edge "
            "records including their metadata, and a count. With limit, it "
            "returns at most that many edges, the highest-weight ones first; "
            "without it, it returns every edge. This is the read "
            "companion to link_thoughts and delete_edge."
        ),
        annotations=_READ_ONLY,
    )
    async def get_edges(
        thought_id: str,
        direction: EdgeDirection = "BOTH",
        limit: PageLimit | None = None,
    ) -> dict[str, Any]:
        async with _tool_errors():
            return await get_edges_impl(
                provider.require_read(), thought_id, direction=direction, limit=limit
            )

    @server.tool(
        name="list_edges",
        description=(
            "List stored edges with optional filters. Filter by edge type, by "
            "knowledge source, by edge metadata, and by scope. metadata_equals "
            "takes a mapping of field name to a required value (exact match on "
            "every pair), and metadata_in takes a mapping of field name to a "
            "list of allowed values (the field must equal one of them). "
            "Metadata keys are simple field names and values are JSON scalars. "
            "scopes keeps only edges whose two endpoints both exist and are in "
            "one of the listed scopes (null is the default scope); it is the "
            "scope of the thoughts at the ends, not of the edge's own metadata. "
            "Every filter is applied before the limit and the offset, so a page "
            "is full whenever enough matching edges remain, and consecutive "
            "pages select each matching stored row once while the matching rows "
            "and their order do not change between them. Page through results "
            "with limit and offset; the response carries the limit and offset "
            "that were applied. Returns full edge records including their "
            f"metadata, and a count. {_EDGE_ORDERING_NOTE}. {_SCOPE_IS_A_LABEL}"
        ),
        annotations=_READ_ONLY,
    )
    async def list_edges(
        edge_type: EdgeType | None = None,
        source: KnowledgeSource | None = None,
        metadata_equals: dict[str, JsonScalar] | None = None,
        metadata_in: dict[str, list[JsonScalar]] | None = None,
        limit: PageLimit = DEFAULT_EDGE_LIST_LIMIT,
        *,
        offset: PageOffset = 0,
        scopes: Annotated[
            Scopes | None,
            Field(
                description=(
                    "Keep only edges whose two endpoints both exist and are in these scopes: "
                    "a list of scope names, where null names the default scope. Omit, or "
                    "send null, to read every scope. " + _SCOPE_IS_A_LABEL
                )
            ),
        ] = None,
    ) -> dict[str, Any]:
        async with _tool_errors():
            return await list_edges_impl(
                provider.require_read(),
                edge_type=edge_type,
                source=source,
                metadata_equals=metadata_equals,
                metadata_in=metadata_in,
                limit=limit,
                offset=offset,
                scopes=scopes,
            )

    @server.tool(
        name="get_actions",
        description=(
            "List the actions recorded on a thought, by the thought's "
            "identifier. Returns full action records, the thought_id, and a "
            "count of the actions on this page. Page through them with limit and "
            "offset. The actions are ordered by action_id, which carries no "
            "meaning beyond keeping the pages stable while the thought's actions "
            "do not change. A thought with no actions, and an identifier that "
            "names no thought, both return an empty page. This is the read "
            "companion to store_action and update_action."
        ),
        annotations=_READ_ONLY,
    )
    async def get_actions(
        thought_id: str,
        limit: PageLimit = DEFAULT_LIST_LIMIT,
        offset: PageOffset = 0,
    ) -> dict[str, Any]:
        async with _tool_errors():
            return await get_actions_impl(
                provider.require_read(), thought_id, limit=limit, offset=offset
            )

    if read_only:
        return

    @server.tool(
        name="store_thought",
        description=texts.store_thought,
        annotations=_WRITE,
    )
    async def store_thought(
        essence: Essence,
        content: Content,
        thought_type: ThoughtType = ThoughtType.NOTE,
        priority: Priority = Priority.P3,
        source: Source = "agent",
        *,
        confidence: Confidence | None = None,
        thought_id: SuppliedId | None = None,
        deduplicate: WireBool = False,
        expires_after_seconds: Annotated[
            ExpiresAfterSeconds | None,
            Field(
                description=(
                    "Seconds from now until the thought expires, from 1 to "
                    "3155760000. Omit, or send null, to use the store's configured "
                    "default expiry, or no expiry when the store has none."
                )
            ),
        ] = None,
        metadata: Annotated[
            ThoughtMetadata | None,
            Field(
                description=(
                    "Metadata to store with the thought: field names (letters, digits and "
                    "underscores) to JSON scalars or to objects of the same shape; no lists. "
                    "It cannot hold the key scope: use the scope argument. Omit, or send "
                    "null, for none. With deduplicate, a matched thought keeps its own "
                    "metadata."
                )
            ),
        ] = None,
        visibility: Annotated[
            ThoughtVisibility | None,
            Field(
                description=(
                    "The thought's visibility field. Omit, or send null, for the default, "
                    "selective. With deduplicate, a matched thought keeps its own visibility. "
                    "It is not access control."
                )
            ),
        ] = None,
        scope: Annotated[
            ScopeName | None,
            Field(
                description=(
                    "The memory scope to store the thought in: a name of 1 to 64 characters "
                    "of lowercase letters, digits and _ . : -, starting with a letter or a "
                    "digit. Omit, or send null, for the default scope. With deduplicate, only "
                    "a thought of the same scope is matched. " + _SCOPE_IS_A_LABEL
                )
            ),
        ] = None,
    ) -> dict[str, Any]:
        async with _tool_errors(entity="thought"):
            return await store_thought_impl(
                provider.require(),
                essence,
                content,
                thought_type=thought_type,
                priority=priority,
                source=source,
                confidence=confidence,
                thought_id=thought_id,
                deduplicate=deduplicate,
                expires_after_seconds=expires_after_seconds,
                metadata=metadata,
                visibility=visibility,
                scope=scope,
            )

    @server.tool(
        name="update_thought",
        description=texts.update_thought,
        annotations=_WRITE,
    )
    async def update_thought(
        thought_id: str,
        essence: Annotated[Essence | None, Field(description=_UNCHANGED)] = None,
        content: Annotated[Content | None, Field(description=_UNCHANGED)] = None,
        priority: Annotated[Priority | None, Field(description=_UNCHANGED)] = None,
        lifecycle_status: Annotated[LifecycleStatus | None, Field(description=_UNCHANGED)] = None,
        *,
        confidence: Annotated[Confidence | None, Field(description=_UNCHANGED)] = None,
        metadata: Annotated[
            ThoughtMetadata | None,
            Field(
                description=(
                    "New metadata, replacing the stored metadata whole: field names (letters, "
                    "digits and underscores) to JSON scalars or to objects of the same shape; "
                    "no lists. The thought's scope is kept. It cannot hold the key scope. "
                    + _UNCHANGED
                )
            ),
        ] = None,
        visibility: Annotated[ThoughtVisibility | None, Field(description=_UNCHANGED)] = None,
        clear: Annotated[
            list[ClearableThoughtField] | None,
            Field(
                description=(
                    "Fields to remove from the thought, by name. Confidence and metadata can "
                    "be removed; clearing metadata keeps the thought's scope. Do not also give "
                    "a value for a field you clear."
                )
            ),
        ] = None,
    ) -> dict[str, Any]:
        async with _tool_errors(entity="thought"):
            return await update_thought_impl(
                provider.require(),
                thought_id,
                essence=essence,
                content=content,
                priority=priority,
                lifecycle_status=lifecycle_status,
                confidence=confidence,
                metadata=metadata,
                visibility=visibility,
                clear=clear,
            )

    @server.tool(
        name="link_thoughts",
        description=(
            "Create a typed edge between two existing thoughts, identified by "
            "their identifiers. Choose the edge type and optionally a weight "
            "in [0.0, 1.0]. Optionally attach a metadata object (simple field "
            "names to JSON scalars) that list_edges can later filter on. Both "
            "endpoints must already exist. An edge is unique per (source, "
            "target, type): linking the same pair with the same type twice is "
            "rejected rather than ignored. The SUPERSEDES type is refused: the "
            "store writes that edge itself when one thought replaces another."
        ),
        annotations=_WRITE,
    )
    async def link_thoughts(
        from_thought_id: SuppliedId,
        to_thought_id: SuppliedId,
        edge_type: EdgeType,
        weight: EdgeWeight = DEFAULT_EDGE_WEIGHT,
        *,
        edge_id: SuppliedId | None = None,
        metadata: EdgeMetadata | None = None,
    ) -> dict[str, Any]:
        async with _tool_errors(entity="edge"):
            return await link_thoughts_impl(
                provider.require(),
                from_thought_id,
                to_thought_id,
                edge_type,
                weight=weight,
                edge_id=edge_id,
                metadata=metadata,
            )

    @server.tool(
        name="delete_thought",
        description=(
            "Delete a thought by its identifier. Use this to remove a memory "
            "that is wrong or no longer wanted. This cascades: the thought's "
            "edges, embeddings, and action records are deleted with it. "
            "Returns whether a thought was removed; deleting an identifier "
            "that does not exist is not an error and simply reports that "
            "nothing was removed."
        ),
        annotations=_WRITE_DESTRUCTIVE,
    )
    async def delete_thought(thought_id: str) -> dict[str, Any]:
        async with _tool_errors(entity="thought"):
            return await delete_thought_impl(provider.require(), thought_id)

    @server.tool(
        name="delete_edge",
        description=(
            "Delete an edge between two thoughts by its identifier. Use this to "
            "remove a relationship that is wrong or no longer wanted. Returns "
            "whether an edge was removed; deleting an identifier that does not "
            "exist is not an error and simply reports that nothing was removed."
        ),
        annotations=_WRITE_DESTRUCTIVE,
    )
    async def delete_edge(edge_id: str) -> dict[str, Any]:
        async with _tool_errors(entity="edge"):
            return await delete_edge_impl(provider.require(), edge_id)

    @server.tool(
        name="verify_journal",
        description=(
            "Verify the integrity of the journal, the tamper-evident, hash-chained "
            "record of the changes made to the store. It recomputes each entry's "
            "hash over all its stored fields, including its identifier and "
            "timestamp, compares that with the stored hash, and checks each "
            "entry's link to the one before it. An entry changed in any field, "
            "text moved from one field into the next, an entry deleted from the "
            "middle or a reordering is found. Entries written before engrava "
            "0.8.0 verify in the earlier format, which does not cover their "
            "identifiers, timestamps, field boundaries or the exact stored text of "
            "their change (an equal JSON value written differently, or an empty "
            "value in place of a missing one, still verifies); legacy_entries "
            "counts them. It reads the whole journal, one hash per entry, so a "
            "long journal takes proportionally longer, and it changes nothing. It "
            "works whether or not journaling is switched on now, since it reads "
            "the entries already recorded. status is verified when every entry "
            "checked out, broken when one did not or cannot be read "
            "(first_invalid_sequence and error say where and why), and empty when "
            "the journal holds no entries: nothing was verified, and journaling "
            "may be off. The check cannot show that entries were removed from the "
            "end of the journal, or that a journal was rewritten with every hash "
            "recomputed. It checks the entries recorded when it starts; an entry "
            "added while it runs is checked by the next call. not_checked lists "
            "these limits. This tool is not offered in read-only mode."
        ),
        annotations=_READ_ONLY,
    )
    async def verify_journal() -> dict[str, Any]:
        async with _tool_errors():
            return await verify_journal_impl(provider.require())

    @server.tool(
        name="invalidate_thought",
        description=texts.invalidate_thought,
        annotations=_WRITE_DESTRUCTIVE_REPEATED,
    )
    async def invalidate_thought(thought_id: str, valid_until: str) -> dict[str, Any]:
        async with _tool_errors(entity="thought"):
            return await invalidate_thought_impl(provider.require(), thought_id, valid_until)

    @server.tool(
        name="invalidate_edge",
        description=(
            "Closes the edge's validity window at valid_until, an ISO-8601 "
            "timestamp that you must give (a value without an offset is read as "
            "UTC). Not a delete: the edge stays stored and readable. No other "
            "record's validity is changed (no cascade). An earlier valid_until is overwritten. "
            "Calling this again with the earlier value sets it back, but a window "
            "that was open (no valid_until) cannot be reopened through this "
            "server. Returns the edge's identifier, valid_from and valid_until."
        ),
        annotations=_WRITE_DESTRUCTIVE,
    )
    async def invalidate_edge(edge_id: str, valid_until: str) -> dict[str, Any]:
        async with _tool_errors(entity="edge"):
            return await invalidate_edge_impl(provider.require(), edge_id, valid_until)

    @server.tool(
        name="store_action",
        description=(
            "Create an action record on an existing thought: a record of an "
            "action the thought led to, such as a command, a tool call, a "
            "message or a state change. Give source_thought_id, action_type and "
            "intent, the effect the action is meant to have. status starts at "
            "PLANNED and verification_status at PENDING unless you set them. "
            "raw_metrics_json is kept as given and is not parsed or checked. "
            "Without action_id the server generates one; an action_id that is "
            "already in use is refused, as is a source_thought_id that names no "
            "thought, and nothing is created either way. Returns every field of "
            "the stored action. Deleting the thought deletes its actions. Move "
            "an action on with update_action, and read a thought's actions with "
            "get_actions."
        ),
        annotations=_WRITE,
    )
    async def store_action(
        source_thought_id: SuppliedId,
        action_type: ActionType,
        intent: Intent,
        status: ActionStatus = ActionStatus.PLANNED,
        verification_status: VerificationStatus = VerificationStatus.PENDING,
        *,
        raw_metrics_json: str | None = None,
        action_id: SuppliedId | None = None,
    ) -> dict[str, Any]:
        async with _tool_errors(entity="action"):
            return await store_action_impl(
                provider.require(),
                source_thought_id,
                action_type,
                intent,
                status=status,
                verification_status=verification_status,
                raw_metrics_json=raw_metrics_json,
                action_id=action_id,
            )

    @server.tool(
        name="update_action",
        description=(
            "Change an action's status, its verification_status, or both, by "
            "the action's identifier. Give at least one; omit the other, or "
            "send null, to leave it unchanged. status follows a state machine: "
            "PLANNED goes to EXECUTING or BLOCKED, EXECUTING goes to CONFIRMED "
            "or FAILED, BLOCKED goes back to PLANNED, and CONFIRMED and FAILED "
            "are final. A status change that machine does not allow is refused. "
            "verification_status may be set to any of its values in any status. "
            "Giving the value an action already holds changes nothing, and the "
            "record comes back as it was. Returns every field of the action as "
            "stored. Find an action's identifier with get_actions."
        ),
        annotations=_WRITE_IDEMPOTENT,
    )
    async def update_action(
        action_id: str,
        status: Annotated[ActionStatus | None, Field(description=_UNCHANGED)] = None,
        verification_status: Annotated[
            VerificationStatus | None, Field(description=_UNCHANGED)
        ] = None,
    ) -> dict[str, Any]:
        async with _tool_errors(entity="action"):
            return await update_action_impl(
                provider.require(),
                action_id,
                status=status,
                verification_status=verification_status,
            )
